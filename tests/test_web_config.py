"""容器/反代部署相关的 Web 配置校验。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from mini_agent.bus import MessageBus
from mini_agent.channels import build_channels
from mini_agent.config import ConfigError, MiniConfig, _apply_env


class WebBindConfigTests(unittest.TestCase):
    def test_default_is_loopback_only(self) -> None:
        config = MiniConfig()
        self.assertEqual(config.web_host, "127.0.0.1")
        self.assertFalse(config.web_allow_remote)
        self.assertEqual(config.web_public_hosts, [])

    def test_non_loopback_requires_explicit_optin(self) -> None:
        with self.assertRaises(ConfigError):
            MiniConfig(web_host="0.0.0.0")
        config = MiniConfig(web_host="0.0.0.0", web_allow_remote=True)
        self.assertTrue(config.web_allow_remote)

    def test_public_hosts_must_be_plain_hostnames(self) -> None:
        with self.assertRaises(ConfigError):
            MiniConfig(web_public_hosts=["https://example.com"])
        with self.assertRaises(ConfigError):
            MiniConfig(web_public_hosts=[None])  # type: ignore[list-item]

    def test_env_overrides_for_container(self) -> None:
        env = {
            "MINI_WEB_HOST": "0.0.0.0",
            "MINI_WEB_ALLOW_REMOTE": "true",
            "MINI_WEB_AUTH_TOKEN": "tok",
            "MINI_WEB_PUBLIC_HOSTS": "a.example.com,b.example.com",
        }
        with patch.dict("os.environ", env, clear=False):
            config = MiniConfig()
            _apply_env(config)
            config.validate()
        self.assertEqual(config.web_host, "0.0.0.0")
        self.assertTrue(config.web_allow_remote)
        self.assertEqual(config.web_auth_token, "tok")
        self.assertEqual(
            config.web_public_hosts, ["a.example.com", "b.example.com"]
        )

    def test_build_channels_passes_remote_options(self) -> None:
        channels = build_channels(
            ["web"],
            MessageBus(),
            web_port=8767,
            web_host="0.0.0.0",
            web_allow_remote=True,
            web_auth_token="tok",
            web_public_hosts=["a.example.com"],
        )
        channel = channels["web"]
        self.assertEqual(channel.host, "0.0.0.0")
        self.assertTrue(channel.allow_remote)
        self.assertEqual(channel.auth_token, "tok")
        self.assertEqual(channel.public_hosts, ["a.example.com"])


if __name__ == "__main__":
    unittest.main()