"""Thin wrappers around the models. Each function takes a system prompt and a user prompt and returns text."""
import os
import subprocess
import tempfile

CLAUDE_BIN = os.environ.get("CLAUDE_BIN", "claude")


def ask_claude(system, user, model="fable", timeout=300):
    """Claude through the Claude Code command line in print mode: no tools, no project files, our system prompt only."""
    with tempfile.TemporaryDirectory() as empty:
        sp = os.path.join(empty, "system.txt")
        with open(sp, "w", encoding="utf-8") as f:
            f.write(system)
        r = subprocess.run(
            [CLAUDE_BIN, "-p", "--model", model, "--system-prompt-file", sp, "--tools", "", "--strict-mcp-config",
             "--setting-sources", "", "--disable-slash-commands"],
            input=user, capture_output=True, text=True, encoding="utf-8", cwd=empty, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or r.stdout.strip())
    return r.stdout.strip()
