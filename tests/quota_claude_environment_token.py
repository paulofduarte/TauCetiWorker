#!/usr/bin/env python3
"""A worker whose only Claude login is $CLAUDE_CODE_OAUTH_TOKEN is paced by Claude's own replies.

The usage endpoint refuses a setup-token (HTTP 403), so it must never be asked. A fake `claude` stands
in for the CLI and prints the reply observed for such a token, which has no five-hour window. Dependency-free; no network.
"""

import _isolated_state  # noqa: F401  (first: see tests/_isolated_state.py)

# isort: split
import json
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from tauceti_worker import loop
from tauceti_worker import quota as quota_module
from tauceti_worker.config import NoProgress

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    print(f"[{'OK ' if ok else 'XX '}] {name}: got={got!r} want={want!r}")
    fails += not ok


TOKEN = "setup-token"
WEEK = {"utilization": 0.05, "resetsAt": int(time.time()) + 3 * 86400, "status": "allowed"}
FIVE = {"utilization": 0.02, "resetsAt": int(time.time()) + 4 * 3600, "status": "allowed"}


@contextmanager
def worker(windows=None, *, login=None, env=None, exit_code=0):
    """A home with no Claude login (or `login`), and a fake `claude` that counts its calls."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / ".claude").mkdir()
        if login:
            (root / ".claude/.credentials.json").write_text(json.dumps({"claudeAiOauth": login}))
        info = {"status": "allowed", "rateLimitType": "seven_day", "unifiedWindows": windows or {"seven_day": WEEK}}
        events = [
            {"type": "rate_limit_event", "rate_limit_info": info},
            {"type": "result", "subtype": "success", "is_error": False, "result": "OK"},
        ]
        fake = root / "claude"
        fake.write_text(
            f"#!{sys.executable}\nimport json, sys\n"
            f"open({str(root / 'calls')!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
            f"print({chr(10).join(map(json.dumps, events))!r})\nsys.exit({exit_code})\n"
        )
        fake.chmod(0o755)
        cfg = SimpleNamespace(
            home=root, wid="w", state=root / "state/w", quota_cache=root / "state/w/cache", logdir=root / "logs"
        )
        cfg.logdir.mkdir()
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_CODE_OAUTH", "TAUCETI_CLAUDE_"))}
        clean |= {"HOME": str(root), "CLAUDE_CODE_OAUTH_TOKEN": TOKEN} | (env or {})
        with (
            patch.dict(os.environ, clean, clear=True),
            patch.object(quota_module, "CLAUDE_CMD", str(fake)),
            patch.object(quota_module, "_claude_keychain_creds", return_value=None),
            patch.object(quota_module, "_http_get_json", side_effect=AssertionError("usage endpoint asked")),
        ):
            yield SimpleNamespace(
                cfg=cfg,
                quota=lambda: quota_module.Quota(cfg),
                calls=lambda: (root / "calls").read_text().splitlines() if (root / "calls").exists() else [],
            )


def launch(w, agent="claude", **options):
    options = {"dry": False, "ignore_quota": False, "fresh": True} | options
    try:
        return loop.resolve_work_model(w.cfg, agent, **options)
    except NoProgress as error:
        return f"NoProgress: {error}"


def states(prov):
    return [w.status for w in prov.windows]


# Inspection never spends.
with worker() as w:
    prov = w.quota().claude(refresh=True)
    check("without a reading Claude is unavailable", prov.available, False)
    check("as a telemetry gap, not a refusal", prov.telemetry_unavailable, True)
    check("inspecting makes no call", w.calls(), [])

    # Launching takes one reading, from the reply, and runs.
    check("ordinary work starts on the reading", launch(w), "claude")
    check("one call was made", len(w.calls()), 1)
    argv = json.loads(w.calls()[0])
    check("on the cheapest model", argv[argv.index("--model") + 1], "claude-haiku-5-5")
    prov = w.quota().claude(refresh=True)
    check("a reply without a five-hour window leaves it idle", states(prov), ["idle", "under-pace"])
    check(
        "the round child reuses the reading",
        (launch(w, already_paced=True, fresh=False), len(w.calls())),
        ("claude", 1),
    )

with worker() as w:
    check("--ignore-quota starts too", launch(w, ignore_quota=True), "claude")

# The limits still gate.
with worker({"seven_day": {**WEEK, "utilization": 1.0}}) as w:
    check("an exhausted week blocks", launch(w).startswith("NoProgress"), True)
    check("--ignore-quota does not override exhaustion", launch(w, ignore_quota=True).startswith("NoProgress"), True)
    check("and it is not probed again", len(w.calls()), 1)
with worker({"seven_day": {**WEEK, "utilization": 0.99}}) as w:
    check("an over-pace week blocks ordinary work", launch(w).startswith("NoProgress"), True)
    check("--ignore-quota overrides pace", launch(w, ignore_quota=True), "claude")

# A call that gives no reading: work waits, --ignore-quota runs, and calls stay bounded.
for label, windows in (
    ("no weekly window", {"five_hour": FIVE}),
    ("an unreadable five-hour window", {"five_hour": {"utilization": "x"}, "seven_day": WEEK}),
):
    with worker(windows) as w:
        check(f"{label} is not a reading", launch(w).startswith("NoProgress"), True)
        check(f"{label}: --ignore-quota still starts", launch(w, ignore_quota=True), "claude")
        check(f"{label}: one call per interval", len(w.calls()), 1)

# A window known to be open does not become idle because a later reply omits it.
with worker() as w:
    q, now = w.quota(), time.time()
    identity = q.claude_stream_identity(dict(os.environ))
    q.note_claude_stream_windows({"five_hour": {**FIVE, "utilization": 0.9}, "seven_day": WEEK}, identity, now - 60)
    q.note_claude_stream_windows({"seven_day": WEEK}, identity, now)
    session = w.quota().claude().windows[0]
    check("an open five-hour window keeps its figure", round(session.used or 0), 90)
    q.note_claude_stream_windows({"seven_day": WEEK}, identity, FIVE["resetsAt"] + 1)
    entry = json.loads(q._raw_path("claude", identity[0]).read_text())
    check("and closes once it has reset", entry["payload"]["five_hour"], None)

# Spending rules.
with worker(env={"TAUCETI_PACE_CLAUDE": "0:0,100:0"}) as w:
    launch(w)
    check("a zero-spend curve makes no call", w.calls(), [])
with worker() as w:
    codex = quota_module.Provider("codex", True, "gpt-5")
    with patch.object(quota_module.Quota, "codex", return_value=codex):
        check("auto that runs Codex makes no Claude call", (launch(w, "auto"), w.calls()), ("codex", []))

# Which login paces is otherwise unchanged.
ORDINARY = {"accessToken": "file-token", "refreshToken": "r", "scopes": ["user:inference", "user:profile"]}
for label, options in (
    ("an ordinary login on file still paces", {"login": ORDINARY}),
    ("so does one whose access token was exported", {"login": {**ORDINARY, "accessToken": TOKEN}}),
    ("a file-only phase still needs the file", {"env": {"TAUCETI_CLAUDE_AGENT_CREDENTIAL": "file"}}),
    ("API billing is untouched", {"env": {"TAUCETI_CLAUDE_BILLING": "api"}}),
):
    with worker(**options) as w:
        login, _ = w.quota()._claude_creds()
        check(label, bool((login or {}).get(quota_module._FROM_ENVIRONMENT)), False)
        check(f"{label}: no probe", w.quota().claude_probe_due(), False)
SAME = {"accessToken": TOKEN, "expiresAt": int((time.time() + 86400) * 1000), "scopes": ["user:inference"]}
with worker(login=SAME, env={"TAUCETI_CLAUDE_AGENT_CREDENTIAL": "file"}) as w:
    check("the same setup-token on file is paced by replies", launch(w), "claude")
with worker() as w:
    other = w.quota().claude_stream_identity({"CLAUDE_CODE_OAUTH_TOKEN": "another-account"})
    check("another token's replies are not shared", other, None)
    check("nor those of an agent with no login", w.quota().claude_stream_identity({}), None)

print(f"\n{'PASS' if not fails else 'FAIL'}: {fails} mismatch(es)")
sys.exit(1 if fails else 0)
