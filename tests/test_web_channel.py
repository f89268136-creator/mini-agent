"""Web 渠道离线测试：HTTP 接口、SSE、安全校验与配置。

不访问模型、不发起外网请求；服务器绑定 127.0.0.1 的随机端口。
"""

from __future__ import annotations

import asyncio
import base64
import http.client
import json
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace

from mini_agent.bus import MessageBus, OutboundMessage
from mini_agent.channels import WebChannel, build_channels, validate_channels
from mini_agent.config import ConfigError, MiniConfig
from mini_agent.memory import MemoryStore
from mini_agent.session.todo import TodoStore


class _FakeSessions:
    """只实现历史查询、会话列表与会话删除需要的接口。"""

    def __init__(self) -> None:
        self.records: dict[str, SimpleNamespace] = {}
        self.deleted: list[str] = []
        self.workspaces: list[dict[str, object]] = [
            {"id": "default", "name": "默认工作区", "sessions": 0}
        ]
        self.workspace_map: dict[str, str] = {}
        self._workspace_seq = 0

    def get_or_create(self, key: str) -> SimpleNamespace:
        if key not in self.records:
            self.records[key] = SimpleNamespace(
                messages=[], summary="", summary_messages=0
            )
        return self.records[key]

    def exists(self, key: str) -> bool:
        return key in self.records

    async def import_session(
        self,
        key: str,
        messages,
        *,
        summary: str = "",
        summary_messages: int = 0,
    ) -> None:
        self.records[key] = SimpleNamespace(
            messages=list(messages),
            summary=summary,
            summary_messages=summary_messages,
        )

    def list_sessions(self, prefix: str = "") -> list[dict[str, object]]:
        items = []
        for key, record in self.records.items():
            if not key.startswith(prefix):
                continue
            first_user = next(
                (m for m in record.messages if m.role == "user" and m.content), None
            )
            items.append(
                {
                    "key": key,
                    "title": (first_user.content[:20] if first_user else "新对话"),
                    "updated_at": "2026-01-01T00:00:00+00:00",
                    "messages": len(record.messages),
                    "workspace": self.workspace_map.get(key, "default"),
                }
            )
        return items

    def delete(self, key: str) -> None:
        self.deleted.append(key)
        self.records.pop(key, None)
        self.workspace_map.pop(key, None)

    def list_workspaces(self) -> list[dict[str, object]]:
        result = []
        for workspace in self.workspaces:
            workspace_id = str(workspace["id"])
            count = sum(
                1
                for key in self.records
                if self.workspace_map.get(key, "default") == workspace_id
            )
            result.append(
                {
                    "id": workspace_id,
                    "name": workspace["name"],
                    "sessions": count,
                }
            )
        return result

    def create_workspace(self, name: str) -> dict[str, object]:
        self._workspace_seq += 1
        workspace = {
            "id": f"ws_test{self._workspace_seq}",
            "name": name,
            "sessions": 0,
        }
        self.workspaces.append(workspace)
        return workspace

    def rename_workspace(self, workspace: str, name: str) -> dict[str, object]:
        for item in self.workspaces:
            if item["id"] == workspace:
                item["name"] = name
                return {"id": workspace, "name": name}
        raise ValueError("工作区不存在")

    def delete_workspace(self, workspace: str) -> int:
        if workspace == "default":
            raise ValueError("默认工作区不能删除")
        keys = [
            key
            for key, value in self.workspace_map.items()
            if value == workspace
        ]
        for key in keys:
            self.delete(key)
        before = len(self.workspaces)
        self.workspaces = [
            item for item in self.workspaces if item["id"] != workspace
        ]
        if len(self.workspaces) == before:
            raise ValueError("工作区不存在")
        return len(keys)

    def move_session(self, key: str, workspace: str) -> None:
        if not any(item["id"] == workspace for item in self.workspaces):
            raise ValueError("工作区不存在")
        self.workspace_map[key] = workspace


class _FakeSubagents:
    def __init__(self) -> None:
        self.cancelled: list[str] = []
        self.tasks_cancelled: list[str] = []
        self.tasks: list[dict] = []

    async def cancel_session(self, key: str) -> int:
        self.cancelled.append(key)
        return 1

    def list_statuses(self, session_key: str | None = None) -> list[dict]:
        if session_key is None:
            return list(self.tasks)
        return [item for item in self.tasks if item.get("session_key") == session_key]

    async def cancel_task(self, task_id: str) -> bool:
        self.tasks_cancelled.append(task_id)
        return any(item.get("task_id") == task_id for item in self.tasks)


class _FakeLoop:
    def __init__(self) -> None:
        self.cancelled: list[str] = []
        self.running: set[str] = set()
        self.subagents = _FakeSubagents()

    async def cancel_turn(self, key: str) -> bool:
        self.cancelled.append(key)
        return True

    def is_turn_active(self, key: str) -> bool:
        return key in self.running

    async def handle_text(
        self,
        *,
        channel: str,
        sender: str,
        text: str,
        session_key: str | None = None,
        on_delta=None,
        on_event=None,
        approval=None,
    ):
        if on_delta is not None:
            await on_delta("你好")
        return OutboundMessage(
            channel=channel,
            to=sender,
            text="你好，这是回答。",
            usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        )


class _FakeKnowledge:
    def __init__(self) -> None:
        self.docs: dict[str, list[str]] = {}
        self.reindexed = 0
        self.last_persist_error: str | None = None

    def stats(self) -> dict[str, object]:
        return {
            "sources": len(self.docs),
            "chunks": sum(len(items) for items in self.docs.values()),
            "chars": sum(len(text) for items in self.docs.values() for text in items),
            "needs_reindex": False,
        }

    def list_sources(self) -> list[dict[str, object]]:
        return [
            {
                "source": name,
                "chunks": len(items),
                "chars": sum(len(text) for text in items),
                "updated_at": "",
            }
            for name, items in self.docs.items()
        ]

    async def ingest(self, content: str, source: str = "", replace_source: bool = False) -> int:
        self.docs[source] = [content]
        return 1

    async def delete_source(self, source: str) -> int:
        return 1 if self.docs.pop(source, None) is not None else 0

    async def reindex(self, force: bool = False) -> int:
        self.reindexed += 1
        return sum(len(items) for items in self.docs.values())


class WebChannelTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.bus = MessageBus()
        self.sessions = _FakeSessions()
        self.memory = MemoryStore(os.path.join(self.tmp.name, "memory"))
        self.todos = TodoStore(os.path.join(self.tmp.name, "todos"))
        self.knowledge = _FakeKnowledge()
        self.loop_ref = _FakeLoop()
        self.config_applied: list[dict] = []
        self.setup_applied: list[dict] = []

        def config_snapshot() -> dict:
            return {
                "enabled": True,
                "config": {
                    "max_concurrent_turns": 8,
                    "stream": True,
                    "tool_approval": "ask",
                },
                "readonly": {
                    "api_base": "http://127.0.0.1:8000/v1",
                    "credential_source": "env",
                },
            }

        async def apply_setup(payload: dict) -> dict:
            self.setup_applied.append(dict(payload))
            return {"ok": True, "credential_source": "file"}

        async def apply_config(payload: dict) -> dict:
            if "api_key" in payload:
                raise ConfigError("端点与密钥请使用首启设置页或 mini-agent login 修改")
            if "web_port" in payload:
                raise ConfigError("不支持在运行时修改：web_port")
            if payload.get("boom"):
                raise RuntimeError("运行时配置接口未启用")
            self.config_applied.append(dict(payload))
            return {
                "ok": True,
                "config_path": "/tmp/config.json",
                "applied": sorted(payload),
                "config": {**config_snapshot()["config"], **payload},
            }

        self.channel = WebChannel(self.bus, port=0)
        self.channel.configure(
            sessions=self.sessions,
            memory=self.memory,
            todos=self.todos,
            knowledge=self.knowledge,
            loop=self.loop_ref,
            model="test-model",
            stream=True,
            max_input_chars=1000,
            version="9.9.9",
            approval_timeout=2.0,
            policy_info={"tool_approval": "ask"},
            disclosure={"model_endpoint": "http://127.0.0.1:8000/v1"},
            config_snapshot=config_snapshot,
            on_config=apply_config,
            on_setup=apply_setup,
        )
        await self.channel.start()
        self.port = self.channel.bound_port
        self.assertTrue(self.port > 0)

    async def asyncTearDown(self) -> None:
        await self.channel.stop()
        self.tmp.cleanup()

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    def request(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            payload = json.dumps(body).encode("utf-8") if body is not None else None
            merged = {"Content-Type": "application/json", **(headers or {})}
            connection.request(method, path, body=payload, headers=merged)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    async def call(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        return await asyncio.to_thread(self.request, method, path, body, headers)

    # ------------------------------------------------------------------
    # 静态页与状态
    # ------------------------------------------------------------------
    async def test_index_and_status(self) -> None:
        status, headers, body = await self.call("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["content-type"])
        page = body.decode("utf-8")
        self.assertIn("mini_agent", page)
        self.assertIn("frame-ancestors 'none'", headers["content-security-policy"])
        # v3 布局关键挂点：工作区、模式选择、思考态
        self.assertIn('id="addWorkspace"', page)
        self.assertIn('id="modeBtn"', page)
        self.assertIn("think-ring", page)
        self.assertIn("workspace-group", page)
        self.assertIn("trace-details", page)
        self.assertIn('id="modelNameInput"', page)

        status, _, body = await self.call("GET", "/api/status")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["model"], "test-model")
        self.assertEqual(data["version"], "9.9.9")
        self.assertTrue(data["memory_enabled"])
        self.assertTrue(data["todos_enabled"])
        self.assertTrue(data["loopback_only"])

    async def test_unknown_path_returns_404(self) -> None:
        status, _, body = await self.call("GET", "/api/nope")
        self.assertEqual(status, 404)
        self.assertIn("error", json.loads(body))

    # ------------------------------------------------------------------
    # 入站消息
    # ------------------------------------------------------------------
    async def test_post_message_publishes_inbound(self) -> None:
        status, _, body = await self.call(
            "POST", "/api/message", {"session": "s1", "text": "你好"}
        )
        self.assertEqual(status, 202)
        self.assertTrue(json.loads(body)["ok"])

        inbound = await asyncio.wait_for(self.bus.consume_inbound(), timeout=2)
        self.assertEqual(inbound.channel, "web")
        self.assertEqual(inbound.sender, "s1")
        self.assertEqual(inbound.session_key, "web:s1")
        self.assertEqual(inbound.text, "你好")

    async def test_mode_maps_to_temperature(self) -> None:
        cases = {"creative": 1.1, "balanced": 0.7, "expert": 0.2}
        for mode, expected in cases.items():
            status, _, _ = await self.call(
                "POST", "/api/message", {"session": "s1", "text": "hi", "mode": mode}
            )
            self.assertEqual(status, 202)
            inbound = await asyncio.wait_for(self.bus.consume_inbound(), timeout=2)
            self.assertAlmostEqual(inbound.temperature, expected)

        status, _, _ = await self.call(
            "POST",
            "/api/message",
            {"session": "s1", "text": "hi", "temperature": 0.45},
        )
        self.assertEqual(status, 202)
        inbound = await asyncio.wait_for(self.bus.consume_inbound(), timeout=2)
        self.assertAlmostEqual(inbound.temperature, 0.45)

    async def test_invalid_payloads_are_rejected(self) -> None:
        cases = [
            ("POST", "/api/message", {"session": "../etc", "text": "x"}, 400),
            ("POST", "/api/message", {"session": "s1", "text": ""}, 400),
            ("POST", "/api/message", {"session": "s1", "text": "x" * 1001}, 413),
            ("GET", "/api/history?session=bad!", None, 400),
            ("GET", "/api/memory?session=", None, 400),
            ("POST", "/api/message", {"session": "s1", "text": "x", "mode": "wild"}, 400),
            ("POST", "/api/message", {"session": "s1", "text": "x", "temperature": 3}, 400),
        ]
        for method, path, body, expected in cases:
            status, _, _ = await self.call(method, path, body)
            self.assertEqual(status, expected, f"{method} {path}")
        self.assertEqual(self.bus.inbound_size(), 0)

    async def test_oversized_body_is_rejected(self) -> None:
        status, _, _ = await self.call(
            "POST",
            "/api/message",
            {"session": "s1", "text": "x" * (130 * 1024)},
        )
        self.assertEqual(status, 413)
        self.assertEqual(self.bus.inbound_size(), 0)

    # ------------------------------------------------------------------
    # 历史 / 记忆 / 清单
    # ------------------------------------------------------------------
    async def test_history_filters_non_chat_messages(self) -> None:
        record = self.sessions.get_or_create("web:s1")
        record.messages = [
            SimpleNamespace(role="system", content="人设"),
            SimpleNamespace(role="user", content="你好"),
            SimpleNamespace(role="assistant", content=None),
            SimpleNamespace(role="tool", content="工具结果"),
            SimpleNamespace(role="assistant", content="在的"),
        ]
        status, _, body = await self.call("GET", "/api/history?session=s1")
        self.assertEqual(status, 200)
        messages = json.loads(body)["messages"]
        self.assertEqual(
            messages,
            [
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "在的"},
            ],
        )

    async def test_memory_and_todos_endpoints(self) -> None:
        self.memory.add("web:s1", "喜欢 Python")
        self.memory.add("web:s1", "正在学习 Agent 框架")
        self.todos.write(
            "web:s1",
            [
                {"content": "读完 loop.py", "status": "completed"},
                {"content": "写一个工具", "status": "in_progress"},
            ],
        )

        status, _, body = await self.call("GET", "/api/memory?session=s1")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertTrue(data["enabled"])
        self.assertEqual(data["entries"][0]["text"], "正在学习 Agent 框架")
        self.assertEqual(len(data["entries"]), 2)

        status, _, body = await self.call("GET", "/api/todos?session=s1")
        self.assertEqual(status, 200)
        items = json.loads(body)["items"]
        self.assertEqual([item["status"] for item in items], ["completed", "in_progress"])

        # 会话隔离：另一个 session 看不到上面的数据
        status, _, body = await self.call("GET", "/api/memory?session=s2")
        self.assertEqual(json.loads(body)["entries"], [])

    async def test_history_includes_turn_metadata(self) -> None:
        record = self.sessions.get_or_create("web:s1")
        record.messages = [
            SimpleNamespace(role="user", content="文档里说了什么？"),
            SimpleNamespace(
                role="assistant",
                content="说了三件事。",
                metadata={
                    "citations": [
                        {
                            "source": "notes.md",
                            "start_line": 3,
                            "end_line": 5,
                            "score": 0.8,
                            "snippet": "三件事……",
                        }
                    ],
                    "tools": [{"id": "t1", "name": "knowledge_search", "status": "done"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
                },
            ),
        ]
        status, _, body = await self.call("GET", "/api/history?session=s1")
        self.assertEqual(status, 200)
        messages = json.loads(body)["messages"]
        self.assertEqual(messages[1]["citations"][0]["source"], "notes.md")
        self.assertEqual(messages[1]["tools"][0]["name"], "knowledge_search")
        self.assertEqual(messages[1]["usage"]["total_tokens"], 18)

    async def test_sessions_endpoint_and_delete(self) -> None:
        record = self.sessions.get_or_create("web:s1")
        record.messages = [SimpleNamespace(role="user", content="你好")]
        self.sessions.get_or_create("cli:local").messages = [
            SimpleNamespace(role="user", content="不该出现")
        ]
        self.memory.add("web:s1", "记住我")
        self.todos.write("web:s1", [{"content": "任务", "status": "pending"}])

        status, _, body = await self.call("GET", "/api/sessions")
        self.assertEqual(status, 200)
        sessions = json.loads(body)["sessions"]
        self.assertEqual([item["session"] for item in sessions], ["s1"])
        self.assertEqual(sessions[0]["messages"], 1)
        self.assertFalse(sessions[0]["running"])

        self.loop_ref.running.add("web:s1")
        status, _, body = await self.call("GET", "/api/sessions")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["sessions"][0]["running"])
        self.loop_ref.running.clear()

        status, _, body = await self.call(
            "POST", "/api/session/delete", {"session": "s1"}
        )
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertTrue(result["ok"])
        self.assertEqual(result["memory_removed"], 1)
        self.assertEqual(result["todos_removed"], 1)
        self.assertIn("web:s1", self.sessions.deleted)
        self.assertIn("web:s1", self.loop_ref.cancelled)
        self.assertIn("web:s1", self.loop_ref.subagents.cancelled)
        self.assertEqual(self.memory.entries("web:s1"), [])
        self.assertEqual(self.todos.items("web:s1"), [])

    async def test_stop_endpoint_cancels_active_turn(self) -> None:
        status, _, body = await self.call("POST", "/api/stop", {"session": "s1"})
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["stopped"])
        self.assertEqual(self.loop_ref.cancelled, ["web:s1"])
        status, _, _ = await self.call("POST", "/api/stop", {"session": "../bad"})
        self.assertEqual(status, 400)

    async def test_quit_endpoint(self) -> None:
        status, _, body = await self.call("GET", "/api/status")
        self.assertFalse(json.loads(body)["can_quit"])
        status, _, _ = await self.call("POST", "/api/quit", {"confirm": True})
        self.assertEqual(status, 501)

        stopped = threading.Event()
        self.channel.set_quit_handler(stopped.set)
        status, _, _ = await self.call("POST", "/api/quit", {"confirm": False})
        self.assertEqual(status, 400)
        self.assertFalse(stopped.is_set())

        status, _, body = await self.call("POST", "/api/quit", {"confirm": True})
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.assertTrue(await asyncio.to_thread(stopped.wait, 2))

        status, _, body = await self.call("GET", "/api/status")
        self.assertTrue(json.loads(body)["can_quit"])

    async def test_approval_flow_over_sse_and_http(self) -> None:
        stream = self.channel.subscribe("s1")
        self.assertIsNotNone(stream)
        task = asyncio.create_task(
            self.channel.request_approval(
                session_key="web:s1",
                sender="s1",
                tool_name="write_file",
                arguments={"path": "a.txt"},
            )
        )
        event = await asyncio.wait_for(asyncio.to_thread(stream.get, 2), timeout=3)
        self.assertEqual(event["type"], "approval")
        self.assertEqual(event["session"], "s1")
        self.assertEqual(event["tool"], "write_file")
        self.assertIn("a.txt", event["arguments"])

        status, _, body = await self.call(
            "POST",
            "/api/approval",
            {"approval_id": event["approval_id"], "approved": True},
        )
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.assertTrue(await asyncio.wait_for(task, timeout=2))

        status, _, body = await self.call(
            "POST", "/api/approval", {"approval_id": "missing", "approved": True}
        )
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(body)["ok"])

    async def test_knowledge_endpoints(self) -> None:
        status, _, body = await self.call("GET", "/api/knowledge")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["enabled"])

        status, _, body = await self.call(
            "POST",
            "/api/knowledge/import",
            {"name": "notes.md", "content": "# 标题\n\n正文内容"},
        )
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual(result["chunks"], 1)
        self.assertEqual(result["source"], "notes.md")

        status, _, body = await self.call(
            "POST", "/api/knowledge/import", {"name": "../evil.md", "content": "x"}
        )
        self.assertEqual(status, 400)
        status, _, _ = await self.call(
            "POST", "/api/knowledge/import", {"name": "a.md", "content": ""}
        )
        self.assertEqual(status, 400)

        status, _, body = await self.call("GET", "/api/knowledge")
        data = json.loads(body)
        self.assertEqual(data["stats"]["sources"], 1)
        self.assertEqual(data["sources"][0]["source"], "notes.md")

        status, _, body = await self.call(
            "POST", "/api/knowledge/delete", {"source": "notes.md"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["removed"], 1)

        status, _, body = await self.call("POST", "/api/knowledge/reindex", {})
        self.assertEqual(status, 200)
        self.assertEqual(self.knowledge.reindexed, 1)

    # ------------------------------------------------------------------
    # OpenAI 兼容 API
    # ------------------------------------------------------------------
    async def test_openai_models_and_completion(self) -> None:
        status, _, body = await self.call("GET", "/v1/models")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["object"], "list")
        self.assertEqual(data["data"][0]["id"], "test-model")

        status, _, body = await self.call(
            "POST",
            "/v1/chat/completions",
            {
                "model": "test-model",
                "user": "alice",
                "messages": [{"role": "user", "content": "你好"}],
            },
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["object"], "chat.completion")
        self.assertEqual(payload["choices"][0]["message"]["content"], "你好，这是回答。")
        self.assertEqual(payload["usage"]["total_tokens"], 3)
        self.assertEqual(payload["session_id"], "alice")

    async def test_openai_stream_emits_chunks_and_done(self) -> None:
        def read_stream() -> bytes:
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            try:
                body = json.dumps(
                    {
                        "model": "test-model",
                        "stream": True,
                        "messages": [{"role": "user", "content": "流式测试"}],
                    }
                ).encode("utf-8")
                connection.request(
                    "POST",
                    "/v1/chat/completions",
                    body=body,
                    headers={"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertIn(
                    "text/event-stream", response.getheader("Content-Type") or ""
                )
                received = b""
                while b"[DONE]" not in received:
                    line = response.readline()
                    if not line:
                        break
                    received += line
                return received
            finally:
                connection.close()

        received = await asyncio.to_thread(read_stream)
        self.assertIn(b"chat.completion.chunk", received)
        self.assertIn(b"finish_reason", received)
        self.assertIn(b"[DONE]", received)

    async def test_metrics_exposes_counters(self) -> None:
        await self.call("GET", "/metrics")
        status, headers, body = await self.call("GET", "/metrics")
        self.assertEqual(status, 200)
        self.assertIn("text/plain", headers.get("content-type", ""))
        text = body.decode("utf-8")
        self.assertIn("mini_agent_http_requests_total", text)
        self.assertIn("mini_agent_http_request_duration_seconds_sum", text)

    async def test_request_id_and_structured_error(self) -> None:
        status, headers, _ = await self.call("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertRegex(headers.get("x-request-id", ""), r"^[0-9a-f]{16}$")

        status, headers, body = await self.call("GET", "/api/history")
        self.assertEqual(status, 400)
        payload = json.loads(body)
        self.assertEqual(payload["code"], "invalid_request_error")
        self.assertTrue(payload["request_id"])
        self.assertEqual(headers.get("x-request-id"), payload["request_id"])

        status, _, body = await self.call(
            "POST",
            "/v1/chat/completions",
            {"messages": []},
        )
        self.assertEqual(status, 400)
        error = json.loads(body)["error"]
        self.assertEqual(error["code"], "invalid_request_error")
        self.assertTrue(error["request_id"])

    async def test_openai_bearer_token(self) -> None:
        self.channel._api_token = "secret-token"
        try:
            status, _, body = await self.call("GET", "/v1/models")
            self.assertEqual(status, 401)
            self.assertIn("error", json.loads(body))

            status, _, body = await self.call(
                "GET", "/v1/models", headers={"Authorization": "Bearer secret-token"}
            )
            self.assertEqual(status, 200)

            status, _, _ = await self.call(
                "POST",
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(status, 401)
        finally:
            self.channel._api_token = ""

    async def test_openai_rejects_invalid_body(self) -> None:
        status, _, body = await self.call("POST", "/v1/chat/completions", {})
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(body))
        status, _, _ = await self.call(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "tool", "content": "x"}]},
        )
        self.assertEqual(status, 400)

    async def test_session_export_import_roundtrip(self) -> None:
        from mini_agent.providers.base import Message

        record = self.sessions.get_or_create("web:s1")
        record.messages = [
            Message(role="system", content="sys"),
            Message(role="user", content="你好"),
            Message(role="assistant", content="你好，这是回答。"),
        ]
        record.summary = "更早的摘要"
        record.summary_messages = 2
        self.memory.add("web:s1", "用户喜欢简洁回答")
        self.todos.write("web:s1", [{"content": "整理文档", "status": "pending"}])

        status, headers, body = await self.call(
            "GET", "/api/session/export?session=s1"
        )
        self.assertEqual(status, 200)
        self.assertIn("attachment", headers.get("content-disposition", ""))
        bundle = json.loads(body)
        self.assertEqual(bundle["schema_version"], 1)
        self.assertEqual(bundle["session"]["summary"], "更早的摘要")
        self.assertEqual(len(bundle["session"]["messages"]), 3)
        self.assertEqual(len(bundle["memory"]), 1)
        self.assertEqual(len(bundle["todos"]), 1)

        status, _, body = await self.call(
            "POST",
            "/api/session/import",
            {"session": "s2", "bundle": bundle},
        )
        self.assertEqual(status, 200)
        imported = json.loads(body)
        self.assertEqual(imported["messages"], 3)
        self.assertEqual(imported["memory"], 1)
        self.assertEqual(imported["todos"], 1)
        self.assertIn("web:s2", self.sessions.records)

        # 已存在的会话默认拒绝覆盖
        status, _, _ = await self.call(
            "POST",
            "/api/session/import",
            {"session": "s2", "bundle": bundle},
        )
        self.assertEqual(status, 409)
        status, _, body = await self.call(
            "POST",
            "/api/session/import",
            {"session": "s2", "bundle": bundle, "overwrite": True},
        )
        self.assertEqual(status, 200)

        # 版本不匹配必须在写库前拒绝
        status, _, _ = await self.call(
            "POST",
            "/api/session/import",
            {"session": "s3", "bundle": {"schema_version": 99, "session": {"messages": []}}},
        )
        self.assertEqual(status, 400)

    async def test_image_upload_and_message(self) -> None:
        from mini_agent.agent.tools.policy import configure_policy, workspace_root

        old = workspace_root()
        configure_policy(workspace=self.tmp.name)
        try:
            data = b"\x89PNG\r\n\x1a\n" + b"payload"
            status, _, body = await self.call(
                "POST",
                "/api/upload",
                {"filename": "a.png", "data": base64.b64encode(data).decode()},
            )
            self.assertEqual(status, 200)
            upload_id = json.loads(body)["id"]

            status, headers, body = await self.call("GET", f"/api/uploads/{upload_id}")
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("content-type"), "image/png")
            self.assertEqual(body, data)

            status, _, _ = await self.call(
                "POST", "/api/message", {"session": "s1", "images": [upload_id]}
            )
            self.assertEqual(status, 202)
            inbound = await asyncio.wait_for(self.bus.consume_inbound(), timeout=2)
            self.assertEqual(len(inbound.images), 1)
            self.assertTrue(inbound.text.strip())
            self.assertTrue(inbound.images[0].endswith(upload_id))

            status, _, _ = await self.call(
                "POST",
                "/api/upload",
                {"filename": "a.exe", "data": base64.b64encode(data).decode()},
            )
            self.assertEqual(status, 400)
            status, _, _ = await self.call(
                "POST", "/api/message", {"session": "s1", "images": ["bogus.png"]}
            )
            self.assertEqual(status, 400)
            status, _, _ = await self.call("GET", "/api/uploads/bogus.png")
            self.assertEqual(status, 404)
        finally:
            configure_policy(workspace=old)

    async def test_remote_mode_requires_flag_and_token(self) -> None:
        from mini_agent.channels.web import WebChannel

        with self.assertRaises(ValueError):
            WebChannel(self.bus, host="0.0.0.0")

        self.channel._allow_remote = True
        self.channel._auth_token = "secret-token"
        self.channel._public_hosts = []
        try:
            status, _, _ = await self.call("GET", "/api/status")
            self.assertEqual(status, 401)

            status, _, _ = await self.call(
                "GET", "/api/status", headers={"Authorization": "Bearer wrong"}
            )
            self.assertEqual(status, 401)

            status, _, body = await self.call(
                "GET", "/api/status", headers={"Authorization": "Bearer secret-token"}
            )
            self.assertEqual(status, 200)
            self.assertFalse(json.loads(body)["loopback_only"])

            status, headers, _ = await self.call("GET", "/?token=secret-token")
            self.assertEqual(status, 302)
            self.assertIn("mini_agent_web=secret-token", headers.get("set-cookie", ""))

            status, _, _ = await self.call(
                "GET", "/api/status", headers={"Cookie": "mini_agent_web=secret-token"}
            )
            self.assertEqual(status, 200)
        finally:
            self.channel._allow_remote = False
            self.channel._auth_token = ""
            self.channel._public_hosts = []

    async def test_memory_delete_clear_and_cleanup(self) -> None:
        from mini_agent.providers.base import Message

        record = self.sessions.get_or_create("web:s1")
        record.messages = [Message(role="user", content="你好")]
        self.memory.add("web:s1", "记住：项目使用 Python 3.13")
        self.memory.add("user:local", "用户偏好简洁回答")

        status, _, body = await self.call("GET", "/api/memory?session=s1")
        self.assertEqual(status, 200)
        data = json.loads(body)
        entry_id = data["entries"][0]["id"]
        self.assertEqual(len(data["user_entries"]), 1)

        status, _, _ = await self.call(
            "POST",
            "/api/memory/delete",
            {"session": "s1", "entry_id": entry_id, "scope": "session"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.memory.entries("web:s1"), [])

        status, _, _ = await self.call(
            "POST",
            "/api/memory/clear",
            {"session": "s1", "scope": "user"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.memory.entries("user:local"), [])

        # 清理接口使用可控的重复数据，验证按规范化文本保留最新一条。
        from types import SimpleNamespace

        class _DupMemory:
            def __init__(self) -> None:
                self.items = {
                    "web:s1": [
                        SimpleNamespace(id="a", text="项目背景", created_at="2026-01-01"),
                        SimpleNamespace(id="b", text="项目背景", created_at="2026-01-02"),
                        SimpleNamespace(id="c", text="", created_at="2026-01-03"),
                    ]
                }

            def entries(self, key):
                return list(self.items.get(key, []))

            def remove(self, key, entry_id):
                before = len(self.items.get(key, []))
                self.items[key] = [
                    item for item in self.items.get(key, []) if item.id != entry_id
                ]
                return len(self.items[key]) != before

            def clear(self, key):
                count = len(self.items.get(key, []))
                self.items[key] = []
                return count

        original = self.channel._memory
        self.channel._memory = _DupMemory()
        try:
            status, _, body = await self.call(
                "POST",
                "/api/memory/cleanup",
                {"session": "s1", "scope": "session"},
            )
            self.assertEqual(status, 200)
            result = json.loads(body)
            self.assertEqual(result["removed"], 2)
            self.assertEqual(result["remaining"], 1)
        finally:
            self.channel._memory = original

    async def test_workspace_lifecycle(self) -> None:
        from mini_agent.providers.base import Message

        record = self.sessions.get_or_create("web:s1")
        record.messages = [Message(role="user", content="你好")]
        self.sessions.workspace_map["web:s1"] = "default"

        status, _, body = await self.call("GET", "/api/workspaces")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertTrue(data["enabled"])
        self.assertEqual(data["default"], "default")
        self.assertEqual(data["workspaces"][0]["sessions"], 1)

        status, _, body = await self.call(
            "POST", "/api/workspaces", {"name": "研究"}
        )
        self.assertEqual(status, 200)
        workspace = json.loads(body)["id"]

        status, _, body = await self.call(
            "POST",
            "/api/session/workspace",
            {"session": "s1", "workspace": workspace},
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.sessions.workspace_map["web:s1"], workspace)

        status, _, body = await self.call("GET", "/api/sessions")
        self.assertEqual(json.loads(body)["sessions"][0]["workspace"], workspace)

        status, _, _ = await self.call(
            "POST",
            "/api/message",
            {"session": "s2", "text": "hi", "workspace": workspace},
        )
        self.assertEqual(status, 202)
        await asyncio.wait_for(self.bus.consume_inbound(), timeout=2)
        self.assertEqual(self.sessions.workspace_map["web:s2"], workspace)

        status, _, _ = await self.call(
            "POST",
            "/api/workspaces/rename",
            {"workspace": workspace, "name": "研究组"},
        )
        self.assertEqual(status, 200)

        status, _, _ = await self.call(
            "POST",
            "/api/workspaces/delete",
            {"workspace": workspace, "confirm_name": "错误名称"},
        )
        self.assertEqual(status, 400)

        status, _, body = await self.call(
            "POST",
            "/api/workspaces/delete",
            {"workspace": workspace, "confirm_name": "研究组"},
        )
        self.assertEqual(status, 200)
        # s1 有正文、s2 只有工作区映射（首条消息尚未落盘），两者都要清掉。
        self.assertEqual(json.loads(body)["sessions_removed"], 2)
        self.assertNotIn("web:s1", self.sessions.records)
        self.assertNotIn(workspace, [item["id"] for item in self.sessions.workspaces])

    async def test_model_endpoint_updates_connection(self) -> None:
        status, _, body = await self.call(
            "POST",
            "/api/model",
            {
                "model": "new-model",
                "api_base": "https://api.example.com/v1",
                "api_key": "sk-secret",
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.assertEqual(self.setup_applied[-1]["model"], "new-model")
        self.assertEqual(self.setup_applied[-1]["api_key"], "sk-secret")

        status, _, _ = await self.call(
            "POST", "/api/model", {"model": "", "api_base": "x"}
        )
        self.assertEqual(status, 400)

    async def test_task_list_and_cancel(self) -> None:
        self.loop_ref.subagents.tasks = [
            {
                "task_id": "abc12345",
                "label": "整理文档",
                "task": "整理一份说明",
                "session_key": "web:s1",
                "phase": "running",
                "elapsed_seconds": 1.5,
                "error": None,
            }
        ]
        status, _, body = await self.call("GET", "/api/tasks?session=s1")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertTrue(data["enabled"])
        self.assertEqual(len(data["tasks"]), 1)
        self.assertEqual(data["tasks"][0]["task_id"], "abc12345")

        status, _, body = await self.call(
            "POST", "/api/tasks/cancel", {"task_id": "abc12345"}
        )
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.assertIn("abc12345", self.loop_ref.subagents.tasks_cancelled)

        # 非法 task_id 必须在触达管理器前被拒绝
        status, _, _ = await self.call(
            "POST", "/api/tasks/cancel", {"task_id": "../escape"}
        )
        self.assertEqual(status, 400)

        # 其他会话看不到本会话的任务
        status, _, body = await self.call("GET", "/api/tasks?session=other")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["tasks"], [])

    # ------------------------------------------------------------------
    # SSE
    # ------------------------------------------------------------------
    async def test_sse_delivers_delta_and_final(self) -> None:
        ready = threading.Event()
        events: list[dict] = []

        def reader() -> None:
            connection = http.client.HTTPConnection(
                "127.0.0.1", self.port, timeout=5
            )
            try:
                connection.request("GET", "/api/stream?session=s1")
                response = connection.getresponse()
                while len(events) < 3:
                    line = response.readline()
                    if not line:
                        break
                    if not line.startswith(b"data: "):
                        continue
                    event = json.loads(line[len(b"data: ") :])
                    events.append(event)
                    if event.get("type") == "ready":
                        ready.set()
            finally:
                connection.close()

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        self.assertTrue(await asyncio.to_thread(ready.wait, 3), "SSE 未及时就绪")

        await self.channel.send(
            OutboundMessage(channel="web", to="s1", text="你", partial=True)
        )
        await self.channel.send(
            OutboundMessage(channel="web", to="s1", text="你好", streamed=True)
        )
        await asyncio.to_thread(thread.join, 5)
        self.assertEqual([event["type"] for event in events[:3]], ["ready", "delta", "final"])
        self.assertEqual(events[1]["session"], "s1")
        self.assertEqual(events[2]["session"], "s1")
        self.assertEqual(events[1]["text"], "你")
        self.assertEqual(events[2]["text"], "你好")
        self.assertTrue(events[2]["streamed"])

    async def test_config_endpoint_reads_and_applies(self) -> None:
        status, _, body = await self.call("GET", "/api/config")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertTrue(data["enabled"])
        self.assertEqual(data["config"]["max_concurrent_turns"], 8)
        self.assertIn("api_base", data["readonly"])
        self.assertNotIn(b"api_key", body)
        self.assertNotIn(b"secret", body.lower())

        status, _, body = await self.call(
            "POST", "/api/config", {"max_concurrent_turns": 3, "stream": False}
        )
        self.assertEqual(status, 200, body)
        result = json.loads(body)
        self.assertTrue(result["ok"])
        self.assertEqual(result["applied"], ["max_concurrent_turns", "stream"])
        self.assertEqual(self.config_applied, [{"max_concurrent_turns": 3, "stream": False}])

        status, _, body = await self.call(
            "POST", "/api/config", {"api_key": "sk-should-not-pass"}
        )
        self.assertEqual(status, 400)
        self.assertIn("密钥", json.loads(body)["error"])
        status, _, _ = await self.call("POST", "/api/config", {"web_port": 9000})
        self.assertEqual(status, 400)
        status, _, _ = await self.call("POST", "/api/config", {"boom": True})
        self.assertEqual(status, 503)
        self.assertEqual(len(self.config_applied), 1)

    async def test_sse_unsubscribes_after_stop(self) -> None:
        stream = self.channel.subscribe("s1")
        self.assertIsNotNone(stream)
        self.channel.unsubscribe("s1", stream)
        self.assertEqual(self.channel._subs, {})

    # ------------------------------------------------------------------
    # 来源校验
    # ------------------------------------------------------------------
    async def test_origin_and_host_guards(self) -> None:
        status, _, _ = await self.call(
            "GET", "/api/status", headers={"Origin": "http://evil.example"}
        )
        self.assertEqual(status, 403)
        status, _, _ = await self.call(
            "GET", "/api/status", headers={"Host": "evil.example"}
        )
        self.assertEqual(status, 403)
        status, _, _ = await self.call(
            "GET", "/api/status", headers={"Origin": f"http://127.0.0.1:{self.port}"}
        )
        self.assertEqual(status, 200)

    async def test_non_loopback_host_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WebChannel(self.bus, port=0, host="0.0.0.0")

    # ------------------------------------------------------------------
    # 配置与工厂
    # ------------------------------------------------------------------
    def test_config_web_port(self) -> None:
        config = MiniConfig()
        self.assertEqual(config.web_port, 8767)
        with self.assertRaises(ConfigError):
            MiniConfig(web_port=0)
        with self.assertRaises(ConfigError):
            MiniConfig(channels=["echo", "web"], echo_port=9000, web_port=9000)

    def test_build_channels_includes_web(self) -> None:
        validate_channels(["cli", "web"])
        channels = build_channels(["web"], self.bus, web_port=8799)
        self.assertIsInstance(channels["web"], WebChannel)
        self.assertEqual(channels["web"].port, 8799)


if __name__ == "__main__":
    unittest.main()
