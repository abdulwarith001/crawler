"""
Provider-agnostic LLM inference client.

Communicates with local Ollama, Groq, vLLM, or OpenAI-compatible endpoints
with exponential backoff, rate limit handling, and multi-phase temperatures.
"""

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)


def _auto_load_env():
    """Auto-load variables from repo root .env if not already in os.environ."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    env_path = os.path.join(repo_root, ".env")
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k, v = k.strip(), v.strip().strip("'\"")
                        if k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass

_auto_load_env()


class LLMClient:
    """Protocol for LLM synthesis backends."""

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stop: Optional[List[str]] = None,
    ) -> str:
        raise NotImplementedError


class OpenAICompatibleClient(LLMClient):
    """
    Direct HTTP client for OpenAI-compatible endpoints (Ollama, vLLM, Groq, OpenAI).
    Does not require external dependencies beyond standard library urllib.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5:7b",
        api_key: Optional[str] = None,
        timeout: int = 60,
        max_retries: int = 3,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "ollama")
        self.timeout = timeout
        self.max_retries = max_retries
        self.chat_endpoint = f"{self.base_url}/chat/completions"

    @classmethod
    def from_backend(
        cls,
        backend: str = "ollama",
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 60,
    ) -> "OpenAICompatibleClient":
        """Factory creating configured client for 'ollama', 'groq', or 'deepseek'."""
        b_lower = backend.lower()
        if b_lower == "deepseek":
            b_url = base_url or "https://api.deepseek.com/v1"
            m_name = model or "deepseek-v4-flash"
            key = api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("LLM_API_KEY")
            return cls(base_url=b_url, model=m_name, api_key=key, timeout=timeout)
        elif b_lower == "groq":
            b_url = base_url or "https://api.groq.com/openai/v1"
            m_name = model or "openai/gpt-oss-120b"
            key = api_key or os.environ.get("GROQ_API_KEY") or os.environ.get("LLM_API_KEY")
            return cls(base_url=b_url, model=m_name, api_key=key, timeout=timeout)
        else:
            # Default to local Ollama
            b_url = base_url or "http://localhost:11434/v1"
            m_name = model or "qwen2.5:7b"
            key = api_key or os.environ.get("LLM_API_KEY", "ollama")
            return cls(base_url=b_url, model=m_name, api_key=key, timeout=timeout)

    def check_health(self) -> bool:
        """Verify endpoint connectivity."""
        try:
            req = urllib.request.Request(
                f"{self.base_url}/models",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "NylonCrawler/1.0",
                },
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except Exception as e:
            logger.warning(f"Health check failed for {self.base_url}: {e}")
            return False

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stop: Optional[List[str]] = None,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": max(0.0, min(temperature, 2.0)),
            "max_tokens": max_tokens,
        }
        if stop:
            payload["stop"] = stop
        if "deepseek" in self.model.lower() or "deepseek" in self.base_url.lower():
            payload["thinking"] = {"type": "disabled"}

        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "NylonCrawler/1.0",
        }

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                req = urllib.request.Request(self.chat_endpoint, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    choices = resp_data.get("choices", [])
                    if choices and "message" in choices[0]:
                        return choices[0]["message"].get("content", "").strip()
                    return ""
            except urllib.error.HTTPError as e:
                if e.code in (404, 400, 401):
                    body = ""
                    try:
                        body = e.read().decode("utf-8")
                    except Exception:
                        pass
                    raise RuntimeError(f"LLM request failed with HTTP {e.code} ({e.reason}): {body}")
                if e.code == 429:
                    retry_after = e.headers.get("Retry-After")
                    wait_time = float(retry_after) if retry_after else float(2 ** attempt * 1.5)
                    logger.warning(f"Rate limit (429) hit. Waiting {wait_time:.1f}s (attempt {attempt}/{self.max_retries})...")
                    time.sleep(wait_time)
                    last_err = e
                    continue
                last_err = e
                time.sleep(2 ** attempt)
            except (urllib.error.URLError, TimeoutError) as e:
                last_err = e
                backoff = 2 ** attempt
                time.sleep(backoff)

        raise RuntimeError(f"LLM generation failed after {self.max_retries} attempts: {last_err}")
