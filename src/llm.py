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


def ask_ollama(system, user, model, temperature=0.1, timeout=1800):
    """A local model through Ollama (http://localhost:11434). num_ctx is raised so that all comments fit."""
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    r = _post(f"{host}/api/chat", {"model": model, "stream": False,
                                   "options": {"temperature": temperature, "num_ctx": 16384},
                                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
              timeout)
    return r["message"]["content"].strip()


def ask_gemini(system, user, model, temperature=0.1, timeout=600):
    """Gemini through the free Google AI Studio key (GEMINI_API_KEY in .env)."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={_env('GEMINI_API_KEY')}"
    r = _post(url, {"systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                    "generationConfig": {"temperature": temperature}}, timeout)
    return "".join(p.get("text", "") for p in r["candidates"][0]["content"]["parts"]).strip()


def ask(spec, system, user):
    """spec is backend:model, e.g. claude:opus:medium (model and effort), ollama:gemma4:12b, gemini:gemini-2.5-flash."""
    backend, _, model = spec.partition(":")
    LAST.clear()
    if backend == "claude":
        model, _, effort = model.partition(":")
        return ask_claude(system, user, model, effort=effort or None)
    if backend == "ollama":
        return ask_ollama(system, user, model)
    if backend == "gemini":
        return ask_gemini(system, user, model)
    raise ValueError(f"unknown backend {backend}")
