"""llm.py - one small client that lets every script in this project talk to an LLM.

Author: Manjunath Reddy Aenugu (github.com/Reddy-1608)

Why it exists: rag.py should not care WHICH model answers. It calls LLM().ask(...),
and this file decides where the request goes:

    LLM_BACKEND=ollama  (default) -> free local model through Ollama (http://localhost:11434)
    LLM_BACKEND=openai            -> OpenAI or any OpenAI-compatible API (needs OPENAI_API_KEY)
    LLM_BACKEND=mock              -> no model; offline stand-in for tests (NOT real results)

Settings are read from the environment or from a .env file in the project folder:
    LLM_BACKEND, LLM_MODEL (e.g. llama3.2:3b, qwen2.5:1.5b, gpt-4o-mini), OLLAMA_BASE_URL, OPENAI_API_KEY

Uses only the Python standard library (no requests / openai package needed).
"""
import json
import os
import time
import urllib.error
import urllib.request

BACKENDS = ("ollama", "openai", "mock")


def load_env_file(path=".env"):
    """Read KEY=VALUE lines from .env into os.environ (real environment variables still win)."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.split("#", 1)[0].strip()          # drop comments like  "# ollama | openai | mock"
        if "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


load_env_file()


class LLM:
    def __init__(self, backend=None, model=None, mock_fn=None, timeout=120, retries=2):
        self.backend = (backend or os.getenv("LLM_BACKEND", "ollama")).lower()
        if self.backend not in BACKENDS:
            raise ValueError(f"LLM_BACKEND must be one of {BACKENDS}, got '{self.backend}'")
        default_model = "gpt-4o-mini" if self.backend == "openai" else "llama3.2:3b"
        self.model = model or os.getenv("LLM_MODEL", default_model)
        self.mock_fn = mock_fn
        self.timeout = timeout
        self.retries = retries
        self.calls = 0          # how many requests were made
        self.words = 0          # rough size of prompts + answers (words, not real tokens)
        self.seconds = 0.0      # total time spent waiting for the model

    def chat(self, messages, temperature=0.0, json_mode=False):
        """messages = [{"role": "system"|"user"|"assistant", "content": "..."}] -> answer text
        (content may also be a list of parts, e.g. text + image for vision models)"""
        self.calls += 1
        start = time.perf_counter()
        if self.backend == "mock":
            out = self.mock_fn(messages) if self.mock_fn else default_mock(messages)
        elif self.backend == "ollama":
            out = self._ollama(messages, temperature, json_mode)
        else:
            out = self._openai(messages, temperature, json_mode)
        self.seconds += time.perf_counter() - start
        self.words += sum(len(m["content"].split()) for m in messages if isinstance(m["content"], str)) + len(out.split())
        return out

    def ask(self, prompt, system=None, **kw):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return self.chat(msgs, **kw)

    def _post(self, url, payload, headers=None):
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:      # server answered with an error: don't retry
                raise RuntimeError(f"{self.backend} returned HTTP {e.code}: {e.read().decode()[:300]}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == self.retries:
                    hint = ("Is the Ollama app running? Try:  ollama pull " + self.model
                            if self.backend == "ollama" else "Check your internet connection and OPENAI_BASE_URL.")
                    raise RuntimeError(f"Could not reach {url} ({e}). {hint} "
                                       f"Or run offline with LLM_BACKEND=mock.") from e
                time.sleep(2 ** attempt)              # wait 1s, 2s, ... then try again

    def _ollama(self, messages, temperature, json_mode):
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": temperature}}
        if json_mode:
            payload["format"] = "json"
        return self._post(f"{base}/api/chat", payload)["message"]["content"]

    def _openai(self, messages, temperature, json_mode):
        base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("LLM_BACKEND=openai needs OPENAI_API_KEY in your .env file (never commit .env).")
        payload = {"model": self.model, "messages": messages, "temperature": temperature}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = self._post(f"{base}/chat/completions", payload, {"Authorization": f"Bearer {key}"})
        return data["choices"][0]["message"]["content"]

    def stats(self):
        return {"backend": self.backend, "model": self.model, "calls": self.calls,
                "words": self.words, "seconds": round(self.seconds, 2)}


def default_mock(messages):
    return f"[mock answer] {messages[-1]['content'][:200]}"


def parse_json(text, default=None):
    """Pull the first JSON object out of model text (models often add words around it)."""
    try:
        return json.loads(text)
    except Exception:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e > s:
            try:
                return json.loads(text[s:e + 1])
            except Exception:
                pass
    return default


if __name__ == "__main__":
    # quick self-check:  python llm.py
    llm = LLM()
    print(llm.ask("Say hello in five words."))
    print(llm.stats())
