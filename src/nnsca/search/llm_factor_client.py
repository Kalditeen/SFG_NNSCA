"""OpenAI-compatible client for LLM factorization planning.

Only the factorization plan passes through the LLM.  Every algebraic rewrite,
atom replacement, coefficient extraction, and back-substitution verification
is performed deterministically by SymPy.  API keys are read from environment
variables or a local config file and are never persisted to source or results.
"""

from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


class LLMNotConfiguredError(RuntimeError):
    """Raised when no API key can be loaded."""


@dataclass
class LLMConfig:
    api_base: str
    api_key: str
    model: str
    temperature: float = 0.0
    timeout_seconds: float = 120.0
    max_retries: int = 2
    verify_tls: bool = True

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key.strip())


def load_config(path: str | Path | None = None) -> LLMConfig:
    """Load config with environment variables taking precedence over file."""
    defaults: dict = {
        "api_base": "https://api.deepseek.com",
        "api_key": "",
        "model": "deepseek-chat",
        "temperature": 0.0,
        "timeout_seconds": 120.0,
        "max_retries": 2,
        "verify_tls": True,
    }
    config_path = Path(path) if path is not None else None
    if config_path is not None and config_path.exists():
        data = json.loads(config_path.read_text(encoding="utf-8"))
        defaults.update({key: value for key, value in data.items() if value is not None})

    api_key = (
        os.environ.get("LLM_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or str(defaults["api_key"])
    )
    api_base = (
        os.environ.get("LLM_BASE_URL")
        or os.environ.get("DEEPSEEK_BASE_URL")
        or str(defaults["api_base"])
    )
    model = os.environ.get("LLM_MODEL") or str(defaults["model"])
    return LLMConfig(
        api_base=str(api_base).rstrip("/"),
        api_key=str(api_key),
        model=str(model),
        temperature=float(defaults["temperature"]),
        timeout_seconds=float(defaults["timeout_seconds"]),
        max_retries=int(defaults["max_retries"]),
        verify_tls=bool(defaults["verify_tls"]),
    )


def redacted_config(config: LLMConfig) -> dict:
    return {
        "api_base": config.api_base,
        "api_key_configured": config.is_configured,
        "model": config.model,
        "temperature": config.temperature,
        "timeout_seconds": config.timeout_seconds,
        "max_retries": config.max_retries,
        "verify_tls": config.verify_tls,
    }


def _extract_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("response contains no parseable JSON object")


class LLMFactorClient:
    """Small planning client; it never performs algebra itself."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        if config_path is None:
            default_path = Path(__file__).resolve().parents[3] / "config" / "llm_config.json"
            if default_path.exists():
                config_path = default_path
        self.config = load_config(config_path)
        self.prompt = Path(__file__).resolve().parents[3] / "prompts" / "factorization_prompt.txt"

    def available(self) -> bool:
        return self.config.is_configured

    def redacted_config(self) -> dict:
        return redacted_config(self.config)

    def request_plan(
        self,
        payload: dict,
        previous_plans: list[dict] | None = None,
    ) -> dict:
        """Return an LLM plan attempt record.

        The record includes the parsed plan when successful and only a
        redacted API status; the secret key is never included.
        """
        if not self.config.is_configured:
            return {
                "ok": False,
                "error": "LLM_API_NOT_CONFIGURED",
                "plan": None,
                "raw_responses": [],
            }

        prompt_text = self.prompt.read_text(encoding="utf-8")
        if previous_plans:
            prompt_text += (
                "\n\n前几轮方案如下，仅用于避免重复，不要沿用其中已被机器判为无效的 "
                "atom 划分：\n"
                + json.dumps(previous_plans, ensure_ascii=False, indent=2)
            )
        request = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": [
                {
                    "role": "user",
                    "content": prompt_text + "\n\n" + json.dumps(
                        payload, ensure_ascii=False, indent=2
                    ),
                }
            ],
        }
        url = self.config.api_base + "/chat/completions"
        raw_responses: list[str] = []
        last_error: str | None = None

        for attempt in range(self.config.max_retries):
            body = json.dumps(request).encode("utf-8")
            http_request = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.config.api_key}",
                },
                method="POST",
            )
            if self.config.verify_tls:
                ssl_context = ssl.create_default_context()
                try:
                    import certifi

                    ssl_context.load_verify_locations(certifi.where())
                except Exception:  # noqa: BLE001 - fall back to system trust store
                    pass
            else:
                ssl_context = ssl._create_unverified_context()

            try:
                with urllib.request.urlopen(
                    http_request,
                    timeout=self.config.timeout_seconds,
                    context=ssl_context,
                ) as response:
                    raw = response.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_error = f"HTTP {exc.code}: {detail[:1000]}"
                raw_responses.append(last_error)
                break
            except urllib.error.URLError as exc:
                last_error = f"URL error: {exc.reason}"
                raw_responses.append(last_error)
                break
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {exc}"
                raw_responses.append(last_error)
                break

            raw_responses.append(raw)
            try:
                content = json.loads(raw)["choices"][0]["message"]["content"]
            except Exception:  # noqa: BLE001
                content = raw
            try:
                plan = _extract_json(content)
                return {
                    "ok": True,
                    "error": None,
                    "plan": plan,
                    "raw_responses": raw_responses,
                }
            except Exception as exc:  # noqa: BLE001
                last_error = f"JSON parse failed: {type(exc).__name__}: {exc}"
                request["messages"].append(
                    {"role": "assistant", "content": content}
                )
                request["messages"].append(
                    {
                        "role": "user",
                        "content": (
                            "上一轮不是合法 JSON，请只输出一个 JSON 对象，"
                            "不要包含 Markdown、代码围栏或解释文字。"
                        ),
                    }
                )

        return {
            "ok": False,
            "error": last_error,
            "plan": None,
            "raw_responses": raw_responses,
        }


__all__ = [
    "LLMConfig",
    "LLMNotConfiguredError",
    "LLMFactorClient",
    "load_config",
    "redacted_config",
]
