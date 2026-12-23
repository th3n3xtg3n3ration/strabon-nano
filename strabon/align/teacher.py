"""
The teacher: a stronger open model that writes answers, critiques and verdicts.

{"kind": "ollama", "model": "qwen3:8b"}          a local Ollama server
{"kind": "vllm",   "model": "Qwen/Qwen3-8B"}     a server started for the stage only
{"kind": "openai", "model": "...", "url": "..."} any server you already run

Check the teacher's licence before training on its answers. Many commercial
services forbid it. The Qwen3 weights used here are Apache 2.0.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


class Teacher:
    def __init__(self, config: dict, log_path=None):
        self.kind, self.model = config["kind"], config["model"]
        if self.kind not in ("ollama", "vllm", "openai"):
            raise ValueError(f"unknown teacher kind '{self.kind}', use ollama, vllm or openai")
        self.url = config.get("url") or ("http://127.0.0.1:11434" if self.kind == "ollama"
                                         else "http://127.0.0.1:8011")
        self.parallel = int(config.get("parallel", 2 if self.kind == "ollama" else 32))
        self.context = int(config.get("context", 8192))
        self.memory = float(config.get("memory", 0.85))
        # vLLM pins its own library versions, so it may live in another environment.
        self.python = config.get("python", sys.executable)
        self.log_path, self.server = log_path, None

    def __enter__(self):
        if self.kind == "vllm":
            log = open(self.log_path, "a") if self.log_path else subprocess.DEVNULL
            port = self.url.rsplit(":", 1)[1]
            self.server = subprocess.Popen(
                [self.python, "-m", "vllm.entrypoints.openai.api_server", "--model", self.model,
                 "--host", "127.0.0.1", "--port", port, "--max-model-len", str(self.context),
                 "--gpu-memory-utilization", str(self.memory)], stdout=log, stderr=log)
            self._wait_until_ready()
        return self

    def __exit__(self, *_):
        if self.server:
            self.server.terminate()
            try:
                self.server.wait(60)
            except subprocess.TimeoutExpired:
                self.server.kill()
                self.server.wait()
        elif self.kind == "ollama":     # give the memory back to the next stage
            with contextlib.suppress(OSError):
                self._post("/api/generate", {"model": self.model, "keep_alive": 0}, 30)

    def _wait_until_ready(self, seconds: int = 1800) -> None:
        end = time.time() + seconds
        while time.time() < end:
            if self.server.poll() is not None:
                raise RuntimeError(f"the vLLM server stopped, read {self.log_path}")
            try:
                urllib.request.urlopen(self.url + "/v1/models", timeout=5)
                return
            except OSError:
                time.sleep(3)
        raise RuntimeError("the vLLM server did not become ready")

    def _post(self, path: str, body: dict, timeout: float = 600) -> dict:
        request = urllib.request.Request(self.url + path, json.dumps(body).encode("utf-8"),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def ask(self, messages: list[dict], max_tokens: int = 700, temperature: float = 0.7,
            schema: dict | None = None, seed: int = 0) -> str | dict | None:
        """One answer. With a schema, a dict. None when it was cut off or malformed."""
        for attempt in range(3):
            try:
                text, complete = self._ask_once(messages, max_tokens, temperature, schema,
                                                seed + attempt)
            except urllib.error.HTTPError as error:
                if error.code < 500:        # a wrong model name does not heal by itself
                    raise RuntimeError(f"teacher refused: {error.read().decode()[:300]}") from None
                text, complete = "", False
            except OSError as error:
                if attempt == 2:
                    raise RuntimeError(f"cannot reach the teacher at {self.url}: {error}") from None
                text, complete = "", False
                time.sleep(2 ** attempt)
            if not complete:
                continue
            if schema is None:
                return text.strip()
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                continue
        return None

    def _ask_once(self, messages, max_tokens, temperature, schema, seed):
        if self.kind == "ollama":
            body = {"model": self.model, "messages": messages, "stream": False, "think": False,
                    "options": {"num_predict": max_tokens, "temperature": temperature,
                                "num_ctx": self.context, "seed": seed}}
            if schema:
                body["format"] = schema
            reply = self._post("/api/chat", body)
            return reply["message"]["content"], reply.get("done_reason") == "stop"
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "seed": seed,
                "chat_template_kwargs": {"enable_thinking": False}}
        if schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "answer", "schema": schema}}
        choice = self._post("/v1/chat/completions", body)["choices"][0]
        return choice["message"]["content"] or "", choice["finish_reason"] == "stop"

    def map(self, function, items):
        """Apply function to items in parallel, yielding (item, result) in order."""
        items = list(items)
        with ThreadPoolExecutor(self.parallel) as pool:
            for start in range(0, len(items), self.parallel):
                chunk = items[start:start + self.parallel]
                yield from zip(chunk, pool.map(function, chunk), strict=True)
