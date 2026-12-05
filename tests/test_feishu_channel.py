"""飞书渠道：文本解析、过滤、去重、分片与生命周期（不联网）。"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from mini_agent.bus import OutboundMessage
from mini_agent.channels import feishu_login
from mini_agent.channels.feishu import FeishuChannel, split_text
from mini_agent.config import ConfigError, MiniConfig
from mini_agent.__main__ import _needs_feishu_login, _web_channels
from mini_agent.runtime.preflight import _check_feishu
from mini_agent.utils import credentials


class _Bus:
    def __init__(self) -> None:
        self.inbound: list[object] = []

    async def publish_inbound(self, message) -> None:
        self.inbound.append(message)


class _FakeRunner:
    def __init__(self) -> None:
        self.started = None
        self.stopped = False

    def start(self, client) -> None:
        self.started = client

    def stop(self) -> None:
        self.stopped = True


class _HandlerBuilder:
    def __init__(self) -> None:
        self.handler = None

    def register_p2_im_message_receive_v1(self, handler):
        self.handler = handler
        return self

    def build(self):
        return SimpleNamespace(handler=self.handler)


class _FakeLark:
    class LogLevel:
        INFO = "INFO"

    class EventDispatcherHandler:
        @staticmethod
        def builder(encrypt_key, verification_token):
            return _HandlerBuilder()

    class ws:
        @staticmethod
        def Client(app_id, app_secret, domain=None, event_handler=None, log_level=None):
            return SimpleNamespace(app_id=app_id, handler=event_handler)


class _TestChannel(FeishuChannel):
    def __init__(self, bus, **kwargs) -> None:
        super().__init__(bus, app_id="cli_test", app_secret="secret", **kwargs)
        self.ws = None

    def _load_lark(self):
        return _FakeLark

    def _build_client(self, lark):
        return SimpleNamespace()

    def _build_ws_client(self, lark, handler):
        self.ws = SimpleNamespace(handler=handler)
        return self.ws

    def _fetch_bot_open_id(self):
        return "ou_bot"


def _event(
    *,
    text: str = "hello",
    chat_id: str = "oc_chat",
    chat_type: str = "p2p",
    message_type: str = "text",
    sender_type: str = "user",
    mentions: list | None = None,
    message_id: str = "om_1",
    content: str | None = None,
):
    raw = content if content is not None else json.dumps({"text": text})
    message = SimpleNamespace(
        message_id=message_id,
        chat_id=chat_id,
        chat_type=chat_type,
        message_type=message_type,
        content=raw,
        mentions=mentions or [],
    )
    return SimpleNamespace(
        event=SimpleNamespace(
            message=message,
            sender=SimpleNamespace(sender_type=sender_type),
        )
    )


class _FakeBodyBuilder:
    def __init__(self) -> None:
        self.data: dict = {}

    def receive_id(self, value):
        self.data["receive_id"] = value
        return self

    def msg_type(self, value):
        self.data["msg_type"] = value
        return self

    def content(self, value):
        self.data["content"] = value
        return self

    def build(self):
        return SimpleNamespace(**self.data)


class _FakeRequestBuilder:
    def __init__(self) -> None:
        self.data: dict = {}

    def receive_id_type(self, value):
        self.data["receive_id_type"] = value
        return self

    def request_body(self, value):
        self.data["request_body"] = value
        return self

    def build(self):
        return SimpleNamespace(**self.data)


class _FakeCreateMessageRequest:
    @staticmethod
    def builder():
        return _FakeRequestBuilder()


class _FakeCreateMessageRequestBody:
    @staticmethod
    def builder():
        return _FakeBodyBuilder()


class _FakeMessageAPI:
    def __init__(self, *, ok: bool = True) -> None:
        self.ok = ok
        self.request = None

    def create(self, request):
        self.request = request
        return SimpleNamespace(success=lambda: self.ok, code=0, msg="ok")


class FeishuSendApiTests(unittest.TestCase):
    def _channel(self, api: _FakeMessageAPI) -> FeishuChannel:
        channel = FeishuChannel(_Bus(), app_id="cli_x", app_secret="secret")
        channel._client = SimpleNamespace(
            im=SimpleNamespace(v1=SimpleNamespace(message=api))
        )
        return channel

    def _modules(self) -> dict:
        root = types.ModuleType("lark_oapi")
        api_pkg = types.ModuleType("lark_oapi.api")
        im_pkg = types.ModuleType("lark_oapi.api.im")
        v1 = types.ModuleType("lark_oapi.api.im.v1")
        root.__path__ = []
        api_pkg.__path__ = []
        im_pkg.__path__ = []
        v1.__path__ = []
        v1.CreateMessageRequest = _FakeCreateMessageRequest
        v1.CreateMessageRequestBody = _FakeCreateMessageRequestBody
        api_pkg.im = im_pkg
        im_pkg.v1 = v1
        root.api = api_pkg
        return {
            "lark_oapi": root,
            "lark_oapi.api": api_pkg,
            "lark_oapi.api.im": im_pkg,
            "lark_oapi.api.im.v1": v1,
        }

    def test_send_text_builds_text_message_for_chat_id(self) -> None:
        api = _FakeMessageAPI()
        channel = self._channel(api)
        with mock.patch.dict(sys.modules, self._modules()):
            self.assertTrue(channel._send_text_sync("oc_a", "你好"))

        request = api.request
        self.assertEqual(request.receive_id_type, "chat_id")
        self.assertEqual(request.request_body.receive_id, "oc_a")
        self.assertEqual(request.request_body.msg_type, "text")
        self.assertEqual(
            json.loads(request.request_body.content), {"text": "你好"}
        )

    def test_send_failure_returns_false(self) -> None:
        api = _FakeMessageAPI(ok=False)
        channel = self._channel(api)
        with mock.patch.dict(sys.modules, self._modules()):
            self.assertFalse(channel._send_text_sync("oc_a", "你好"))


class SplitTextTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self) -> None:
        self.assertEqual(split_text("你好", 100, 5), ["你好"])

    def test_long_text_splits_and_truncates(self) -> None:
        chunks = split_text("段落\n" * 200, 100, 3)
        self.assertEqual(len(chunks), 3)
        self.assertIn("已截断", chunks[-1])
        for chunk in chunks[:-1]:
            self.assertLessEqual(len(chunk), 100)

    def test_empty_text_returns_empty(self) -> None:
        self.assertEqual(split_text("   \n ", 100, 3), [])


class FeishuLoginSelectionTests(unittest.TestCase):
    def test_needs_login_when_channel_enabled_without_credentials(self) -> None:
        with mock.patch(
            "mini_agent.__main__.importlib.util.find_spec",
            return_value=object(),
        ):
            self.assertTrue(
                _needs_feishu_login(MiniConfig(channels=["feishu"]))
            )
            self.assertFalse(
                _needs_feishu_login(
                    MiniConfig(
                        channels=["feishu"],
                        feishu_app_id="cli_x",
                        feishu_app_secret="secret",
                    )
                )
            )
            self.assertFalse(_needs_feishu_login(MiniConfig(channels=["web"])))


class WebChannelSelectionTests(unittest.TestCase):
    def test_default_start_includes_configured_channels(self) -> None:
        config = SimpleNamespace(channels=["web", "feishu"])
        self.assertEqual(_web_channels(config, "start"), ["web", "feishu"])

    def test_web_command_only_starts_web(self) -> None:
        config = SimpleNamespace(channels=["web", "feishu"])
        self.assertEqual(_web_channels(config, "web"), ["web"])

    def test_cli_is_excluded_and_web_is_appended(self) -> None:
        self.assertEqual(
            _web_channels(SimpleNamespace(channels=["cli", "feishu"]), "start"),
            ["feishu", "web"],
        )
        self.assertEqual(
            _web_channels(SimpleNamespace(channels=["cli"]), "start"), ["web"]
        )


class FeishuChannelTests(unittest.IsolatedAsyncioTestCase):
    def _channel(self, bus=None, **kwargs) -> _TestChannel:
        return _TestChannel(bus or _Bus(), **kwargs)

    async def test_start_and_stop_with_fake_sdk(self) -> None:
        runner = _FakeRunner()
        channel = self._channel(runner=runner)

        await channel.start()
        self.assertTrue(channel._running)
        self.assertIs(runner.started, channel.ws)
        self.assertEqual(channel._bot_open_id, "ou_bot")

        await channel.stop()
        self.assertFalse(channel._running)
        self.assertTrue(runner.stopped)

    async def test_start_reports_missing_dependency(self) -> None:
        channel = self._channel()
        with mock.patch.object(
            channel, "_load_lark", side_effect=RuntimeError("需要 lark-oapi")
        ):
            with self.assertRaises(RuntimeError):
                await channel.start()
        self.assertFalse(channel._running)

    async def test_p2p_text_is_published_with_chat_session(self) -> None:
        bus = _Bus()
        channel = self._channel(bus)
        channel._running = True

        await channel._on_message(_event(text="  你好  ", chat_id="oc_a"))

        self.assertEqual(len(bus.inbound), 1)
        message = bus.inbound[0]
        self.assertEqual(message.channel, "feishu")
        self.assertEqual(message.sender, "oc_a")
        self.assertEqual(message.text, "你好")
        self.assertEqual(message.session_key, "feishu:oc_a")

    async def test_group_requires_mention_and_strips_it(self) -> None:
        bus = _Bus()
        channel = self._channel(bus)
        channel._running = True
        channel._bot_open_id = "ou_bot"

        await channel._on_message(_event(chat_type="group"))
        self.assertEqual(bus.inbound, [])

        mention = SimpleNamespace(
            key="@_user_1",
            name="机器人",
            id=SimpleNamespace(open_id="ou_bot"),
        )
        await channel._on_message(
            _event(
                chat_type="group",
                text="@_user_1 查一下",
                mentions=[mention],
                message_id="om_2",
            )
        )
        self.assertEqual(len(bus.inbound), 1)
        self.assertEqual(bus.inbound[0].text, "查一下")

    async def test_group_policy_open_and_off(self) -> None:
        bus_open = _Bus()
        channel = self._channel(bus_open, group_policy="open")
        channel._running = True
        await channel._on_message(_event(chat_type="group"))
        self.assertEqual(len(bus_open.inbound), 1)

        bus_off = _Bus()
        channel = self._channel(bus_off, group_policy="off")
        channel._running = True
        await channel._on_message(_event(chat_type="group"))
        self.assertEqual(bus_off.inbound, [])

    async def test_bot_message_and_duplicate_are_ignored(self) -> None:
        bus = _Bus()
        channel = self._channel(bus)
        channel._running = True

        await channel._on_message(_event(sender_type="bot", message_id="om_bot"))
        self.assertEqual(bus.inbound, [])

        await channel._on_message(_event(message_id="om_dup"))
        await channel._on_message(_event(message_id="om_dup"))
        self.assertEqual(len(bus.inbound), 1)

    async def test_allowed_chats_filters_unknown_chat(self) -> None:
        bus = _Bus()
        channel = self._channel(bus, allowed_chats=["oc_allowed"])
        channel._running = True

        await channel._on_message(_event(chat_id="oc_other"))
        await channel._on_message(_event(chat_id="oc_allowed", message_id="om_2"))
        self.assertEqual([item.sender for item in bus.inbound], ["oc_allowed"])

    async def test_non_text_message_is_ignored(self) -> None:
        bus = _Bus()
        channel = self._channel(bus)
        channel._running = True
        await channel._on_message(_event(message_type="image"))
        self.assertEqual(bus.inbound, [])

    async def test_stream_disabled_sends_final_text_directly(self) -> None:
        channel = _TestChannel(_Bus(), stream_enabled=False)
        channel._running = True
        channel._client = SimpleNamespace()
        sent: list[tuple[str, str]] = []
        channel._send_text_sync = lambda chat, text: sent.append((chat, text)) or True

        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="增量", partial=True)
        )
        self.assertEqual(sent, [])
        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="最终答案")
        )
        self.assertEqual(sent, [("oc_a", "最终答案")])

    async def test_send_ignores_partial_and_chunks_final_text(self) -> None:
        channel = self._channel()
        channel._running = True
        channel._client = SimpleNamespace()
        sent: list[tuple[str, str]] = []
        channel._send_text_sync = lambda chat, text: sent.append((chat, text)) or True

        await channel.send(
            OutboundMessage(
                channel="feishu", to="oc_a", text="增量", partial=True
            )
        )
        self.assertEqual(sent, [])

        await channel.send(
            OutboundMessage(
                channel="feishu",
                to="oc_a",
                text="长" * 500,
                event={"type": "tool_start"},
            )
        )
        self.assertEqual(sent, [])

        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="长" * 20_000)
        )
        self.assertEqual(len(sent), 5)
        self.assertTrue(all(chat == "oc_a" for chat, _ in sent))
        self.assertIn("已截断", sent[-1][1])

    async def test_send_drops_when_not_running(self) -> None:
        channel = self._channel()
        sent: list[tuple[str, str]] = []
        channel._send_text_sync = lambda chat, text: sent.append((chat, text)) or True
        await channel.send(OutboundMessage(channel="feishu", to="oc", text="hi"))
        self.assertEqual(sent, [])


class FeishuRegistrationTests(unittest.TestCase):
    def test_begin_and_poll_flow_returns_credentials(self) -> None:
        responses = [
            {"supported_auth_methods": ["client_secret"]},
            {
                "device_code": "device-1",
                "verification_uri_complete": (
                    "https://open.feishu.cn/page/launcher?user_code=abc"
                ),
                "interval": 1,
                "expires_in": 30,
            },
            {
                "client_id": "cli_new",
                "client_secret": "secret_new",
                "user_info": {"tenant_brand": "feishu"},
            },
        ]
        calls: list[str] = []

        def fake_post(base_url: str, body: dict[str, str]):
            calls.append(body["action"])
            return responses.pop(0)

        qr_urls: list[str] = []
        with mock.patch(
            "mini_agent.channels.feishu_login._post_registration",
            side_effect=fake_post,
        ):
            result = feishu_login.register(
                "feishu", on_qr=qr_urls.append, sleep=lambda _: None
            )

        self.assertEqual(calls, ["init", "begin", "poll"])
        self.assertEqual(result["app_id"], "cli_new")
        self.assertEqual(result["app_secret"], "secret_new")
        self.assertIn("/page/cli", qr_urls[0])
        self.assertNotIn("/page/launcher", qr_urls[0])

    def test_poll_failure_returns_none(self) -> None:
        responses = [
            {"supported_auth_methods": ["client_secret"]},
            {
                "device_code": "device-1",
                "verification_uri_complete": "https://open.feishu.cn/page/cli",
                "interval": 1,
                "expires_in": 30,
            },
            {"error": "access_denied"},
        ]

        def fake_post(base_url: str, body: dict[str, str]):
            return responses.pop(0)

        with mock.patch(
            "mini_agent.channels.feishu_login._post_registration",
            side_effect=fake_post,
        ):
            result = feishu_login.register(
                "feishu", on_qr=lambda _: None, sleep=lambda _: None
            )
        self.assertIsNone(result)


class _FakeCardKit:
    def __init__(self) -> None:
        self.created = 0
        self.content_updates: list[object] = []
        self.settings_calls: list[object] = []
        self.card = SimpleNamespace(create=self._create, settings=self._settings)
        self.card_element = SimpleNamespace(content=self._content)

    def _create(self, request):
        self.created += 1
        return SimpleNamespace(
            success=lambda: True, data=SimpleNamespace(card_id="card_1")
        )

    def _content(self, request):
        self.content_updates.append(request)
        return SimpleNamespace(success=lambda: True)

    def _settings(self, request):
        self.settings_calls.append(request)
        return SimpleNamespace(success=lambda: True)


class _FakeIM:
    def __init__(self) -> None:
        self.sent: list[object] = []

    def create(self, request):
        self.sent.append(request)
        return SimpleNamespace(success=lambda: True, code=0, msg="ok")


class FeishuStreamingTests(unittest.IsolatedAsyncioTestCase):
    class _FlakyCardKit(_FakeCardKit):
        def __init__(self, *, code: int, failures: int) -> None:
            super().__init__()
            self.code = code
            self.failures = failures

        def _content(self, request):
            if self.failures:
                self.failures -= 1
                return SimpleNamespace(success=lambda: False, code=self.code, msg="injected")
            return super()._content(request)

    async def test_partial_deltas_create_and_close_stream_card(self) -> None:
        import lark_oapi.api.cardkit.v1  # noqa: F401 - 预热，避免线程首次导入拖慢用例

        channel = _TestChannel(_Bus())
        channel._running = True
        channel.stream_interval = 0.0
        channel.stream_min_chars = 0
        channel.stream_min_new_chars = 0
        cardkit = _FakeCardKit()
        im = _FakeIM()
        channel._client = SimpleNamespace(
            cardkit=SimpleNamespace(v1=cardkit),
            im=SimpleNamespace(v1=SimpleNamespace(message=im)),
        )

        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="你", partial=True)
        )
        await asyncio.sleep(0.3)
        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="好", partial=True)
        )
        await asyncio.sleep(0.2)
        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="你好呀")
        )

        self.assertEqual(cardkit.created, 1)
        self.assertGreaterEqual(len(cardkit.content_updates), 2)
        self.assertGreaterEqual(len(cardkit.settings_calls), 1)
        self.assertEqual(len(im.sent), 1)  # 只有卡片消息，没有重复发文本
        self.assertNotIn("oc_a", channel._streams)

    async def test_duplicate_final_frame_skips_card_update(self) -> None:
        import lark_oapi.api.cardkit.v1  # noqa: F401 - 预热，避免线程首次导入拖慢用例

        channel = _TestChannel(_Bus())
        channel._running = True
        channel.stream_interval = 0.0
        channel.stream_min_chars = 0
        channel.stream_min_new_chars = 0
        cardkit = _FakeCardKit()
        im = _FakeIM()
        channel._client = SimpleNamespace(
            cardkit=SimpleNamespace(v1=cardkit),
            im=SimpleNamespace(v1=SimpleNamespace(message=im)),
        )

        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="你", partial=True)
        )
        await asyncio.sleep(0.2)
        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="好", partial=True)
        )
        await asyncio.sleep(0.1)
        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="你好")
        )

        self.assertEqual(channel.stream_metrics()["final_skip"], 1)
        self.assertEqual(len(im.sent), 1)
        self.assertNotIn("oc_a", channel._streams)

    async def test_transient_update_retries_then_keeps_card(self) -> None:
        import lark_oapi.api.cardkit.v1  # noqa: F401

        channel = _TestChannel(_Bus())
        channel._running = True
        channel.stream_interval = 0.0
        channel.stream_min_chars = 0
        channel.stream_min_new_chars = 0
        cardkit = self._FlakyCardKit(code=429, failures=1)
        im = _FakeIM()
        channel._client = SimpleNamespace(
            cardkit=SimpleNamespace(v1=cardkit),
            im=SimpleNamespace(v1=SimpleNamespace(message=im)),
        )

        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="你", partial=True)
        )
        await asyncio.sleep(0.1)
        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="好", partial=True)
        )
        await asyncio.sleep(0.3)
        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="你好")
        )

        metrics = channel.stream_metrics()
        self.assertEqual(metrics["card_retry"], 1)
        self.assertEqual(metrics["card_retry_success"], 1)
        self.assertEqual(len(im.sent), 1)
        self.assertNotIn("oc_a", channel._streams)

    async def test_failed_update_falls_back_to_tail_only(self) -> None:
        import lark_oapi.api.cardkit.v1  # noqa: F401

        channel = _TestChannel(_Bus())
        channel._running = True
        channel.stream_interval = 0.0
        channel.stream_min_chars = 0
        channel.stream_min_new_chars = 0
        cardkit = self._FlakyCardKit(code=400, failures=10)
        im = _FakeIM()
        channel._client = SimpleNamespace(
            cardkit=SimpleNamespace(v1=cardkit),
            im=SimpleNamespace(v1=SimpleNamespace(message=im)),
        )

        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="你", partial=True)
        )
        await asyncio.sleep(0.1)
        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="好", partial=True)
        )
        await asyncio.sleep(0.1)
        await channel.send(
            OutboundMessage(channel="feishu", to="oc_a", text="你好呀")
        )

        self.assertEqual(len(im.sent), 2)  # 先卡片消息，再尾部文本
        tail_text = json.loads(im.sent[1].body.content)["text"]
        self.assertTrue(tail_text.startswith("（续）"))
        self.assertIn("好呀", tail_text)
        self.assertEqual(channel.stream_metrics()["tail_fallback"], 1)


class FeishuCredentialTests(unittest.TestCase):
    def test_secret_roundtrip_via_credentials_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "credentials.json"
            with (
                mock.patch.dict(
                    os.environ, {"MINI_CREDENTIALS_FILE": str(path)}
                ),
                mock.patch(
                    "mini_agent.utils.credentials._keyring", return_value=None
                ),
            ):
                source = credentials.save_feishu_secret("cli_x", "secret")
                key, read_source = credentials.load_feishu_secret("cli_x")
        self.assertEqual(source, "file")
        self.assertEqual((key, read_source), ("secret", "file"))

    def test_save_result_writes_app_id_not_secret(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / ".mini_agent.json"
            config_path.write_text("{}", encoding="utf-8")
            with mock.patch(
                "mini_agent.utils.credentials.save_feishu_secret",
                return_value="keyring",
            ):
                path, source = feishu_login.save_result(
                    {
                        "app_id": "cli_new",
                        "app_secret": "secret_new",
                        "domain": "feishu",
                    },
                    str(config_path),
                )
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.assertEqual(source, "keyring")
        self.assertEqual(data["feishu_app_id"], "cli_new")
        self.assertNotIn("feishu_app_secret", data)
        self.assertIn("feishu", data["channels"])


    def test_expired_device_code_refreshes_qr(self) -> None:
        begin = {
            "device_code": "device-1",
            "verification_uri_complete": "https://open.feishu.cn/page/cli",
            "interval": 1,
            "expires_in": 30,
        }
        responses = [
            {"supported_auth_methods": ["client_secret"]},
            begin,
            {"error": "expired_token"},
            {"supported_auth_methods": ["client_secret"]},
            {**begin, "device_code": "device-2"},
            {"client_id": "cli_new", "client_secret": "secret_new"},
        ]

        def fake_post(base_url: str, body: dict[str, str]):
            return responses.pop(0)

        qr_urls: list[str] = []
        with mock.patch(
            "mini_agent.channels.feishu_login._post_registration",
            side_effect=fake_post,
        ):
            result = feishu_login.register(
                "feishu",
                on_qr=qr_urls.append,
                on_expire=lambda: None,
                sleep=lambda _: None,
            )
        self.assertEqual(result["app_id"], "cli_new")
        self.assertEqual(len(qr_urls), 2)


class FeishuConfigTests(unittest.TestCase):
    def test_unconfigured_feishu_is_allowed_until_login(self) -> None:
        cfg = MiniConfig(channels=["feishu"])
        self.assertEqual(cfg.feishu_app_id, "")
        self.assertEqual(cfg.feishu_domain, "feishu")
        result = _check_feishu(cfg)
        self.assertEqual(result.status, "error")
        self.assertIn("feishu-login", result.action)

    def test_config_defaults(self) -> None:
        cfg = MiniConfig(
            channels=["feishu"],
            feishu_app_id="cli_x",
            feishu_app_secret="secret",
        )
        self.assertEqual(cfg.feishu_domain, "feishu")
        self.assertEqual(cfg.feishu_group_policy, "mention")
        self.assertEqual(cfg.feishu_max_message_chars, 3_500)

    def test_domain_and_group_policy_are_validated(self) -> None:
        with self.assertRaises(ConfigError):
            MiniConfig(feishu_domain="bad")
        with self.assertRaises(ConfigError):
            MiniConfig(feishu_group_policy="bad")

    def test_preflight_reports_missing_dependency(self) -> None:
        cfg = MiniConfig(
            channels=["feishu"],
            feishu_app_id="cli_x",
            feishu_app_secret="secret",
        )
        with mock.patch(
            "mini_agent.runtime.preflight.importlib.util.find_spec",
            return_value=None,
        ):
            result = _check_feishu(cfg)
        self.assertEqual(result.status, "error")
        self.assertIn("lark-oapi", result.detail)
        self.assertIn("feishu", result.action)

    def test_preflight_ok_when_channel_disabled(self) -> None:
        result = _check_feishu(MiniConfig(channels=["cli"]))
        self.assertEqual(result.status, "ok")


if __name__ == "__main__":
    unittest.main()