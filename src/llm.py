"""Thin wrappers around the models. Each function takes a system prompt and a user prompt and returns text."""
import os
import subprocess
import tempfile

CLAUDE_BIN = os.environ.get("CLAUDE_BIN", "claude")


LAST = {}  # metadata of the last call (exact model id, effort, token counts), saved with every result


def ask_claude(system, user, model="fable", timeout=600, effort=None):
    """Claude through the Claude Code command line in print mode: no tools, no project files, our system prompt only.
    effort: low, medium, high, xhigh or max (None = the default of the command line)."""
    import json
    with tempfile.TemporaryDirectory() as empty:
        sp = os.path.join(empty, "system.txt")
        with open(sp, "w", encoding="utf-8") as f:
            f.write(system)
        cmd = [CLAUDE_BIN, "-p", "--model", model, "--system-prompt-file", sp, "--tools", "", "--strict-mcp-config",
               "--setting-sources", "", "--disable-slash-commands", "--output-format", "json"]
        if effort:
            cmd += ["--effort", effort]
        r = subprocess.run(cmd, input=user, capture_output=True, text=True, encoding="utf-8", cwd=empty, timeout=timeout)
    if r.returncode != 0 and not r.stdout.strip().startswith("{"):
        raise RuntimeError(r.stderr.strip() or r.stdout.strip())
    out = json.loads(r.stdout)
    # the command line may also call a small helper model, so the answering model is the one with most output tokens
    mu = out.get("modelUsage", {})
    model_id = max(mu, key=lambda k: mu[k].get("outputTokens", 0)) if mu else model
    usage = mu.get(model_id, {})
    LAST.clear()
    LAST.update({"model_id": model_id, "all_models": list(mu), "effort": effort or "default",
                 "output_tokens": usage.get("outputTokens"), "thinking_tokens": usage.get("thinkingTokens"),
                 "stop_reason": out.get("stop_reason")})
    if out.get("is_error"):
        raise RuntimeError(out.get("result", "error"))
    return out.get("result", "").strip()


def _env(name):
    """Read a key from the environment or from the local .env file (never committed)."""
    if os.environ.get(name):
        return os.environ[name]
    path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            k, _, v = line.strip().partition("=")
            if k == name:
                return v.strip().strip('"')
    raise RuntimeError(f"{name} is not set (put it in .env)")


def _post(url, body, timeout):
    import json
    import urllib.request
    req = urllib.request.Request(url, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class LocalFailure(RuntimeError):
    """A local model gave no usable answer: reason is loop, length (cut at the token cap) or deadline."""
    def __init__(self, reason, text, meta):
        super().__init__(reason)
        self.reason, self.text, self.meta = reason, text, meta


def looping(text, tail=60, window=6000, times=20):
    """True when the last 60 characters occur 20 times in the last 6000. Checked on all pilot answers of the local
    models: answers that finished had at most 11 repeats, every answer that ran into a repetition loop reached 20."""
    return len(text) >= tail * times and text[-window:].count(text[-tail:]) >= times


_THINKS = {}


def ollama_thinks(model, host):
    """Whether Ollama lists the model as a thinking model (its reasoning comes back apart from the answer)."""
    import json
    import urllib.request
    if model not in _THINKS:
        req = urllib.request.Request(f"{host}/api/show", json.dumps({"model": model}).encode("utf-8"), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            _THINKS[model] = "thinking" in json.loads(r.read().decode("utf-8")).get("capabilities", [])
    return _THINKS[model]


def ask_ollama(system, user, model, temperature=0.1, seed=None, num_ctx=16384, num_predict=None, deadline=1200, think=None):
    """A local model through Ollama (http://localhost:11434), streamed so that a failure is caught early.
    Raises LocalFailure on a repetition loop (stopped as soon as it is detected), on an answer cut at the token cap,
    and when one answer takes longer than deadline seconds. num_predict defaults to 4096 tokens (the longest finished
    answer in the pilot was 2322) and, for thinking models, to whatever the context window leaves after the prompt.
    The model stays loaded for an hour between calls, which avoids unloading and reloading it for every profile.
    think=False turns off the reasoning step of a thinking model (None = the model's default)."""
    import json
    import time
    import urllib.request
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    thinks = ollama_thinks(model, host) and think is not False
    if num_predict is None:
        num_predict = -2 if thinks else 4096  # -2 = until the context window is full
    options = {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict}
    if seed is not None:
        options["seed"] = seed
    body = {"model": model, "stream": True, "keep_alive": "1h", "options": options, **({"think": think} if think is not None else {}),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(f"{host}/api/chat", json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    content, thinking, last, start, checked = [], [], {}, time.time(), 0
    meta = {"model_id": model, "temperature": temperature, "seed": seed, "num_ctx": num_ctx, "num_predict": num_predict, "thinks": thinks,
            "think": "default" if think is None else think}

    def fail(reason):
        meta.update(seconds=round(time.time() - start, 1), output_tokens=last.get("eval_count"))
        raise LocalFailure(reason, "".join(thinking) + "\n\n" + "".join(content), meta)

    try:  # 600 s without a single token counts as a hang
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                if not line.strip():
                    continue
                last = json.loads(line)
                if last.get("error"):
                    raise RuntimeError(last["error"])
                msg = last.get("message", {})
                content.append(msg.get("content", ""))
                thinking.append(msg.get("thinking", ""))
                n = sum(map(len, content)) + sum(map(len, thinking))
                if n - checked >= 200:  # check every 200 new characters
                    checked = n
                    if looping("".join(content)) or looping("".join(thinking)):
                        fail("loop")
                    if time.time() - start > deadline:
                        fail("deadline")
                if last.get("done"):
                    break
    except TimeoutError:
        fail("deadline")
    text = "".join(content).strip()
    meta.update(model_id=last.get("model", model), output_tokens=last.get("eval_count"), prompt_tokens=last.get("prompt_eval_count"),
                stop_reason=last.get("done_reason"), seconds=round(time.time() - start, 1))
    if last.get("eval_count") and last.get("eval_duration"):
        meta["tokens_per_second"] = round(last["eval_count"] / last["eval_duration"] * 1e9, 2)
    meta["thinking"] = "".join(thinking).strip()
    if last.get("done_reason") == "length" or not text:
        fail("length" if last.get("done_reason") == "length" else "empty")
    LAST.update(meta)
    return text


class QuotaExhausted(RuntimeError):
    """The daily free tier quota of a model is used up. Retrying the same day does not help."""


def ask_gemini(system, user, model, temperature=0.1, timeout=600, tries=6):
    """Gemini through the free Google AI Studio key (GEMINI_API_KEY in .env).
    Waits and retries on 429 (free tier rate limit) and 503 (high demand). A blocked answer returns "" (counted as a refusal)."""
    import json
    import time
    import urllib.error
    import urllib.request
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = json.dumps({"systemInstruction": {"parts": [{"text": system}]},
                       "contents": [{"role": "user", "parts": [{"text": user}]}],
                       "generationConfig": {"temperature": temperature}}).encode("utf-8")
    for i in range(tries):
        req = urllib.request.Request(url, body, {"Content-Type": "application/json", "x-goog-api-key": _env("GEMINI_API_KEY")})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                r = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                err = json.loads(e.read().decode("utf-8") or "{}").get("error", {})
                ids = [v.get("quotaId", "") for d in err.get("details", []) for v in d.get("violations", [])]
                if any("PerDay" in q for q in ids):
                    raise QuotaExhausted(f"{model}: daily quota used up ({', '.join(ids)})") from None
            if e.code in (429, 503) and i < tries - 1:
                time.sleep(30 * (i + 1))
                continue
            raise
    usage = r.get("usageMetadata", {})
    cand = (r.get("candidates") or [{}])[0]
    LAST.update(model_id=r.get("modelVersion", model), thinking="default", prompt_tokens=usage.get("promptTokenCount"),
                output_tokens=usage.get("candidatesTokenCount"),
                thinking_tokens=usage.get("thoughtsTokenCount"), stop_reason=cand.get("finishReason"),
                block_reason=r.get("promptFeedback", {}).get("blockReason"))
    return "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought")).strip()


def ask(spec, system, user, ollama_options=None):
    """spec is backend:model, e.g. claude:opus:medium (model and effort), ollama:gemma4:12b, gemini:gemini-2.5-flash."""
    backend, _, model = spec.partition(":")
    LAST.clear()
    if backend == "claude":
        model, _, effort = model.partition(":")
        return ask_claude(system, user, model, effort=effort or None)
    if backend == "ollama":
        return ask_ollama(system, user, model, **(ollama_options or {}))
    if backend == "gemini":
        return ask_gemini(system, user, model)
    raise ValueError(f"unknown backend {backend}")
