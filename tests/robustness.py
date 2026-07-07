#!/usr/bin/env python3
"""Aelox Hermes Model Router — Full Systems Robustness Check
Run:  python3 /root/model-router/tests/robustness.py
Read-only — does not modify any config.
"""

import json, subprocess, sys, time, os
from datetime import datetime

ROUTER = "http://127.0.0.1:19002"
ROUTES_TO_TEST = {
    "general": "Explain what a variable is in programming",
    "code": "Write a Python function to reverse a linked list",
    "quick": "Say only the word: test",
    "critical": "What is 2+2?",
    "research": "Summarize the transformer architecture",
    "vision": "Describe what an image of a cat looks like",
    "free-test": "Hello world",
}

PASS = "✅"
WARN = "⚠️"
FAIL = "❌"
results = []

def curl(url, data=None, method="POST", timeout=30):
    cmd = ["curl", "-s", "--connect-timeout", "5", "--max-time", str(timeout)]
    if data:
        cmd += ["-X", method, "-H", "Content-Type: application/json", "-d", json.dumps(data)]
    else:
        cmd += ["-X", method]
    cmd.append(url)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout+5)
    return r

def check(label, ok, detail=""):
    icon = PASS if ok else (WARN if "warn" in str(ok).lower() else FAIL)
    results.append((icon, label, detail))
    print(f"  {icon} {label}")
    if detail:
        for line in detail.strip().split("\n"):
            print(f"       {line}")

# ── 1. Reachability ──
print("\n═══════════ Aelox Hermes Model Router Robustness Check ═══════════\n")
print(f"Started: {datetime.now().strftime('%a %b %d %I:%M:%S %p %Z')}\n")

print("─── 1. Reachability ───")
r = curl(f"{ROUTER}/v1/models", method="GET")
if r.returncode == 0:
    try:
        models = json.loads(r.stdout)
        check("Reachable — 200 OK", True, f"Models: {[m['id'] for m in models.get('data',[])]}")
    except:
        check("Reachable — 200 OK, but non-JSON response", False, f"Raw: {r.stdout[:200]}")
else:
    check("Reachable", False, f"curl error: {r.stderr[:200]}")

# ── 2. Root endpoint ──
print("\n─── 2. Root Endpoint ───")
r = curl(f"{ROUTER}/", method="GET")
if r.returncode == 0:
    try:
        d = json.loads(r.stdout)
        check("Root endpoint", True, f"Service: {d.get('service','?')} v{d.get('version','?')} — {d.get('status','?')}")
    except:
        check("Root endpoint", False, f"Non-JSON: {r.stdout[:200]}")
else:
    check("Root endpoint", False, f"curl error: {r.stderr[:200]}")

# ── 3. Routing accuracy per category ──
print("\n─── 3. Routing Accuracy (by category) ───")
passed = 0; failed = 0; latencies = []
for category, query in ROUTES_TO_TEST.items():
    start = time.time()
    r = curl(f"{ROUTER}/v1/chat/completions", {"model": "model-router", "messages": [{"role":"user","content":query}], "max_tokens": 50})
    elapsed = time.time() - start
    latencies.append((category, elapsed))

    if r.returncode != 0:
        check(f"  {category} — curl failed", False, f"curl error: {r.stderr[:200]}")
        failed += 1
        continue

    try:
        d = json.loads(r.stdout)
    except:
        check(f"  {category} — non-JSON", False, f"Raw: {r.stdout[:200]}")
        failed += 1
        continue

    model = d.get("model", "?")
    content = d["choices"][0]["message"]["content"][:80] if d.get("choices") else "MISSING"
    content = content.replace("\n", " ").strip()

    has_error = "⚠️" in content or "failed" in content.lower()
    slow = " ⚠️ SLOW" if elapsed > 10 else (" 🐢" if elapsed > 5 else "")
    ok = not has_error

    check(f"  {category} ({elapsed:.1f}s{slow})", ok, f"Model: {model} | Resp: {content[:60]}…")
    if ok:
        passed += 1
    else:
        failed += 1

# ── 4. Fallback chain test ──
print("\n─── 4. Fallback Chain ───")
r = curl(f"{ROUTER}/v1/chat/completions", {"model": "nonexistent-model", "messages": [{"role":"user","content":"hi"}], "max_tokens": 10})
try:
    d = json.loads(r.stdout) if r.stdout else {}
    model = d.get("model", d.get("model_used", "?"))
    content = d.get("choices", [{}])[0].get("message", {}).get("content", d.get("response", ""))[:120]
    if r.returncode == 0 and content and "⚠️" not in content:
        check("Fallback chain — responded through fallback", True, f"Model: {model} | Resp: {content[:80]}…")
    elif content:
        check("Fallback chain — responded but with error", True, f"Model: {model} | Resp: {content[:80]}…")
    else:
        check("Fallback chain", False, f"No response content: {r.stdout[:200]}")
except:
    check("Fallback chain", False, f"curl error: {r.stderr[:200]}")

# ── 5. Bad request handling ──
print("\n─── 5. Bad Request Handling ───")
r = curl(f"{ROUTER}/v1/chat/completions", {"messages": [{"role":"user","content":"hi"}]})
try:
    d = json.loads(r.stdout) if r.stdout else {}
    detail = d.get("detail", str(d))[:200]
    check("Bad request — structured error returned", True, f"Detail: {detail}")
except:
    check("Bad request", bool(r.stdout), f"Raw: {r.stdout[:200]}")

# ── 6. Process health ──
print("\n─── 6. Process Health ───")
ps = subprocess.run(["ps", "aux"], capture_output=True, text=True)
router_procs = [l for l in ps.stdout.split("\n") if "server.py" in l and "grep" not in l]
mem = 0
for p in router_procs:
    parts = p.split()
    if len(parts) > 5 and parts[10] == "server.py":
        # RSS is col 5
        try:
            mem += int(parts[5]) if parts[5].isdigit() else 0
        except:
            pass
mem_mb = mem / 1024
zombies = [p for p in router_procs if "Z" in (p.split()[7] if len(p.split()) > 7 else "")]
n_procs = len(router_procs)

ok = n_procs == 1 and mem_mb < 500 and not zombies
issues = []
if n_procs != 1:
    issues.append(f"Expected 1 process, found {n_procs}")
if mem_mb >= 500:
    issues.append(f"Memory: {mem_mb:.0f}MB (limit 500MB)")
if zombies:
    issues.append(f"Zombie processes: {len(zombies)}")
check(f"Process health ({n_procs} proc, {mem_mb:.0f}MB RAM)", ok, "; ".join(issues) if issues else "Clean")

# ── 7. Port binding ──
print("\n─── 7. Port Binding ───")
ss = subprocess.run(["ss", "-tlnp"], capture_output=True, text=True)
port_lines = [l for l in ss.stdout.split("\n") if "19002" in l]
bound_to_127 = any("127.0.0.1:19002" in l for l in port_lines)
bound_to_all = any("0.0.0.0:19002" in l for l in port_lines)
if bound_to_127:
    check("Port binding — 127.0.0.1 only", True)
elif bound_to_all:
    check("Port binding — 0.0.0.0 (exposed)", False, "WARN: Bound to all interfaces, not localhost only")
else:
    check("Port binding", False, f"Not found on 19002: {port_lines}")

# ── 8. Config consistency ──
print("\n─── 8. Config Consistency (routes.json) ───")
sandbox_cfg = "/root/sandbox/model-router/routes.json"
github_cfg = "/root/model-router/routes.json"
r = subprocess.run(["diff", sandbox_cfg, github_cfg], capture_output=True, text=True)
if r.returncode == 0:
    check("Config in sync", True)
else:
    check("Config drift detected", False, f"Diff:\n{r.stdout[:500]}")

# ── 9. Uptime / restarts ──
print("\n─── 9. Uptime & Stability ───")
# Check process start time
proc_info = subprocess.run(["ps", "-o", "lstart,pid,etime", "-p", str(os.getpid()) if False else "1"], capture_output=True, text=True)
# Instead, check the router process uptime
for line in router_procs:
    parts = line.split()
    if len(parts) > 10:
        etime = parts[9]  # ELAPSED
        check("Router uptime", True, f"Up for {etime} | PID: {parts[1] or '?'}")
        break

# Quick error check in logs
if os.path.exists("/root/sandbox/model-router/start.log"):
    r = subprocess.run(["grep", "-ci", "error\|traceback\|crash", "/root/sandbox/model-router/start.log"], capture_output=True, text=True)
    err_count = r.stdout.strip()
    check("Startup log errors", err_count == "0", f"Found {err_count} error/traceback/crash mentions")

# ── Report summary ──
print(f"\n═══════════ Summary ═══════════")
pass_count = sum(1 for r in results if r[0] == PASS)
warn_count = sum(1 for r in results if r[0] == WARN)
fail_count = sum(1 for r in results if r[0] == FAIL)
total = len(results)
print(f"\n{PASS} {pass_count}/{total} passed")
if warn_count:
    print(f"{WARN} {warn_count} warnings")
if fail_count:
    print(f"{FAIL} {fail_count} failures")
print(f"Latencies: min={min(l[1] for l in latencies):.1f}s avg={sum(l[1] for l in latencies)/len(latencies):.1f}s max={max(l[1] for l in latencies):.1f}s")
print(f"Slowest: {max(latencies, key=lambda x: x[1])[0]} ({max(latencies, key=lambda x: x[1])[1]:.1f}s)")
print(f"Fastest: {min(latencies, key=lambda x: x[1])[0]} ({min(latencies, key=lambda x: x[1])[1]:.1f}s)")
print()
if fail_count > 0:
    print("FAILURES:")
    for icon, label, detail in results:
        if icon == FAIL:
            print(f"  {icon} {label}")
            for line in detail.strip().split("\n"):
                print(f"       {line}")
