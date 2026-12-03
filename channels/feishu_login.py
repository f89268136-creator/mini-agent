"""飞书应用扫码注册（设备码流程）。

普通用户不应该手工创建应用、复制 App Secret。这里复用飞书开放平台的
``/oauth/v1/app/registration`` 设备码流程：用户扫码授权后，飞书会在用户
自己的企业里创建一个机器人应用，并返回 App ID / App Secret。

流程（与 nanobot 的 qr_register 一致）：

    init   -> 检查是否支持 client_secret 认证
    begin  -> 拿到 device_code 与二维码 URL
    poll   -> 用户扫码后拿到 client_id / client_secret

成功后凭据写入系统钥匙串，配置文件只保存 App ID 与 domain。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Callable
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

_ACCOUNTS_URLS = {
    "feishu": "https://accounts.feishu.cn",
    "lark": "https://accounts.larksuite.com",
}
_REGISTRATION_PATH = "/oauth/v1/app/registration"
_REQUEST_TIMEOUT = 10
_DEFAULT_EXPIRE_SECONDS = 600


@dataclass(frozen=True)
class RegistrationStart:
    device_code: str
    qr_url: str
    interval: int
    expire_in: int


def _accounts_base(domain: str) -> str:
    return _ACCOUNTS_URLS.get(domain, _ACCOUNTS_URLS["feishu"])


def _post_registration(base_url: str, body: dict[str, str]) -> dict:
    """POST 表单到注册端点；飞书在 4xx 时也返回 JSON，因此总是解析响应体。"""
    request = Request(
        f"{base_url}{_REGISTRATION_PATH}",
        data=urlencode(body).encode("utf-8"),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=_REQUEST_TIMEOUT) as response:
            raw = response.read()
    except HTTPError as exc:
        raw = exc.read()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"飞书注册接口返回了无法解析的响应: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("飞书注册接口返回的不是 JSON 对象")
    return payload


def begin_registration(domain: str = "feishu") -> RegistrationStart:
    """启动设备码流程，返回 device_code 与扫码地址。"""
    domain = domain if domain in _ACCOUNTS_URLS else "feishu"
    base_url = _accounts_base(domain)

    init = _post_registration(base_url, {"action": "init"})
    methods = init.get("supported_auth_methods") or []
    if methods and "client_secret" not in methods:
        raise RuntimeError(
            "当前飞书环境不支持 client_secret 认证方式："
            f"{methods}"
        )

    result = _post_registration(
        base_url,
        {
            "action": "begin",
            "archetype": "PersonalAgent",
            "auth_method": "client_secret",
            "request_user_info": "open_id",
        },
    )
    device_code = result.get("device_code")
    qr_url = result.get("verification_uri_complete") or result.get("verification_uri")
    if not isinstance(device_code, str) or not device_code:
        raise RuntimeError(
            "飞书未返回 device_code: "
            f"{result.get('error') or result}"
        )
    if not isinstance(qr_url, str) or not qr_url:
        raise RuntimeError("飞书未返回授权二维码地址")

    parsed = urlsplit(qr_url)
    if (
        parsed.scheme == "https"
        and parsed.netloc in {"open.feishu.cn", "open.larksuite.com"}
        and parsed.path == "/page/launcher"
    ):
        qr_url = urlunsplit(parsed._replace(path="/page/cli"))

    interval = result.get("interval")
    expire_in = result.get("expires_in", result.get("expire_in"))
    return RegistrationStart(
        device_code=device_code,
        qr_url=qr_url,
        interval=interval if isinstance(interval, int) and interval > 0 else 5,
        expire_in=(
            expire_in
            if isinstance(expire_in, int) and expire_in > 0
            else _DEFAULT_EXPIRE_SECONDS
        ),
    )


def poll_once(device_code: str, domain: str = "feishu") -> dict:
    """轮询一次；返回 status=pending/succeeded/failed。"""
    base_url = _accounts_base(domain)
    result = _post_registration(
        base_url,
        {
            "action": "poll",
            "device_code": device_code,
            "tp": "ob_app",
        },
    )

    user_info = result.get("user_info")
    if isinstance(user_info, dict) and user_info.get("tenant_brand") == "lark":
        domain = "lark"

    app_id = result.get("client_id")
    app_secret = result.get("client_secret")
    if isinstance(app_id, str) and app_id and isinstance(app_secret, str) and app_secret:
        return {
            "status": "succeeded",
            "app_id": app_id,
            "app_secret": app_secret,
            "domain": domain,
        }

    error = result.get("error", "")
    if error in ("access_denied", "expired_token"):
        return {"status": "failed", "error": error, "domain": domain}
    return {"status": "pending", "domain": domain}


def register(
    domain: str = "feishu",
    *,
    on_qr: Callable[[str], None],
    on_expire: Callable[[], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    qr_ttl: float = 300.0,
    total_timeout: float = 900.0,
) -> dict | None:
    """完整扫码流程；成功返回 app_id/app_secret/domain，失败/超时返回 None。

    飞书扫码用的 user_code 有效期通常短于设备码，所以按 ``qr_ttl``
    （默认 5 分钟）主动刷新二维码；用户没扫时不会拿着一个失效码干等。
    """
    deadline = time.monotonic() + max(30.0, total_timeout)
    current_domain = domain
    while time.monotonic() < deadline:
        start = begin_registration(current_domain)
        on_qr(start.qr_url)
        qr_deadline = min(
            deadline,
            time.monotonic() + max(30.0, min(float(start.expire_in), qr_ttl)),
        )
        while time.monotonic() < qr_deadline:
            result = poll_once(start.device_code, current_domain)
            current_domain = result.get("domain", current_domain)
            if result.get("status") == "succeeded":
                return {
                    "app_id": result["app_id"],
                    "app_secret": result["app_secret"],
                    "domain": result.get("domain", current_domain),
                }
            if result.get("status") == "failed":
                # access_denied 是用户主动拒绝，不再刷新；expired_token 则换码。
                if result.get("error") == "access_denied":
                    return None
                break
            sleep(start.interval)
        if on_expire is not None and time.monotonic() < deadline:
            on_expire()
    return None


def print_qr(url: str) -> None:
    """终端展示二维码；没装 qrcode 包时退回打印 URL。"""
    try:
        import qrcode  # type: ignore[import-not-found]
    except ImportError:
        print("\n用飞书 App 打开或扫码授权：")
        print(url)
        return
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.make(fit=True)
    print("\n用飞书 App 扫码授权：\n")
    qr.print_ascii(invert=True)
    print()


def save_result(result: dict, config_path: str | None = None) -> tuple[str, str]:
    """保存凭据（Secret 进钥匙串）并把 App ID/domain 写入配置文件。"""
    from dataclasses import replace

    from ..config import load_file_config, write_config
    from ..utils import credentials

    app_id = str(result.get("app_id") or "").strip()
    app_secret = str(result.get("app_secret") or "").strip()
    domain = str(result.get("domain") or "feishu").strip().lower()
    if domain not in _ACCOUNTS_URLS:
        domain = "feishu"
    if not app_id or not app_secret:
        raise RuntimeError("扫码结果缺少 App ID 或 App Secret")

    source = credentials.save_feishu_secret(app_id, app_secret)
    base = load_file_config(config_path)
    channels = list(base.channels)
    if "feishu" not in channels:
        channels.append("feishu")
    candidate = replace(
        base,
        channels=channels,
        feishu_app_id=app_id,
        feishu_app_secret=app_secret,
        feishu_domain=domain,
    )
    path = write_config(candidate, config_path)
    return path, source