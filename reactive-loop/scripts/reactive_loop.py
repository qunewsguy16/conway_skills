#!/usr/bin/env python3
"""reactive_loop: the OPAL reactive-optimizer pattern for any iterative process.

OPAL (OPtimizer with an Agent in the Loop; Bai, Liang, Teoh, Sitzmann, 2026) wraps a PyTorch optimizer so a
coding agent can rewrite it while the model trains. This file carries the same contract to loops that are not
PyTorch training: a probe-encode CRF search, a walk-forward backtest, a retrieval eval, any loop that applies
settings and gets a score back.

  task.py                yours, fixed for the agent: GOAL, TOTAL_STEPS, KNOBS, BASELINE, run_step(step, params)
  workspace/policy.py    the agent's: propose(step, history, state) -> knob values for this step
  workspace/analysis.py  the agent's: analyze(history, memory) -> {"report": ..., "wake": ...} or None

Decisions come at scheduled steps (a fifth of them in the first 5 percent by default). A new policy runs on
trial for TRIAL steps; an error, an invalid proposal or a GUARD breach puts the previous version back. Every
version is kept in programs/. With --backend keep nothing ever changes, so a keep run must match the baseline
run step for step: check that first, it costs nothing. Held-out steps (HOLDOUT_STEPS) judge the final policy on
data no run step read. Named LOCKS are claimed before step 1 and released on any exit (see reactive_locks.py).

Stdlib only, Python 3.10+. Not a sandbox: the agent's programs run inside this process.
Commands: run, baseline, check, estimate, show, say, compare. See --help of each.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

from reactive_locks import held_locks
from reactive_report import estimate, load_result, read_events, report_md, show_lines, summarize  # noqa: F401

VERSION = "0.2.0"
ALLOWED_IMPORTS = {"math", "statistics", "random", "json", "collections", "itertools", "functools", "bisect",
                   "heapq", "copy", "fractions", "decimal", "__future__"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "__builtins__", "globals", "locals", "vars",
                   "breakpoint", "input", "getattr", "setattr", "delattr", "memoryview", "type", "object"}
FORBIDDEN_ATTRS = {"sys", "os", "io", "re", "inspect", "codecs", "builtins", "importlib", "subprocess", "socket",
                   "shutil", "pathlib", "ctypes", "gc", "types", "weakref", "numbers", "open", "system", "popen",
                   "exec", "eval", "compile", "modules", "loader", "decoder", "encoder", "scanner"}
FORBIDDEN_ATTR_PREFIXES = ("_", "gi_", "cr_", "ag_", "f_", "tb_", "co_", "func_")  # frames, code, tracebacks
EARLY_FRACTION, EARLY_SHARE = 0.05, 0.2

STARTING_POLICY = '''"""Starting policy: the baseline settings at every step, so the run is unchanged until you edit this."""
BASELINE = {baseline}


def propose(step, history, state):
    return dict(BASELINE)
'''

STARTING_ANALYSIS = '''"""Starting analysis: score statistics since the previous call."""
import statistics

EVERY = {every}


def analyze(history, memory):
    seen = memory.get("seen", 0)
    new = [h for h in history[seen:] if h["score"] is not None]
    memory["seen"] = len(history)
    if not new:
        return None
    scores = [h["score"] for h in new]
    report = {{"steps": [new[0]["step"], new[-1]["step"]], "mean": statistics.fmean(scores),
              "min": min(scores), "max": max(scores)}}
    if len(scores) > 2:
        xs = list(range(len(scores)))
        report["slope_per_step"] = statistics.linear_regression(xs, scores).slope
    return {{"report": report}}
'''

PROTOCOL_PATH = Path(__file__).with_name("protocol.md")


def jcopy(x):
    """A plain-JSON deep copy; raises TypeError if x is not JSON-serialisable."""
    return json.loads(json.dumps(x))


def now():
    return round(time.time(), 3)


def write_atomic(path, text):
    """Write so that a reader polling for the file never sees it half written."""
    tmp = Path(f"{path}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


# ---------------------------------------------------------------- task, knobs, programs

def load_task(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("reactive_task", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    for name in ("GOAL", "TOTAL_STEPS", "KNOBS", "BASELINE", "run_step"):
        if not hasattr(mod, name):
            raise SystemExit(f"reactive_loop: {path} must define {name}")
    defaults = {"SCORE_KEY": "score", "HIGHER_IS_BETTER": True, "TRIAL": 3, "REDO_SAFE": False, "FACTS": "",
                "EXTRA_IMPORTS": (), "GUARD": None, "validate": None, "LOCKS": ()}
    for k, v in defaults.items():
        if not hasattr(mod, k):
            setattr(mod, k, v)
    mod.SOURCE = path
    mod.BASELINE = check_params(mod.BASELINE, mod.KNOBS, {})
    return mod


def check_params(params, knobs, baseline):
    """Full, normalised knob values, or ValueError. Missing knobs come from baseline."""
    if not isinstance(params, dict):
        raise ValueError(f"policy returned {type(params).__name__}, not a dict")
    unknown = sorted(set(params) - set(knobs))
    if unknown:
        raise ValueError(f"unknown knobs {unknown}; the surface is {sorted(knobs)}")
    out = dict(baseline)
    out.update(params)
    for name, spec in knobs.items():
        if name not in out:
            raise ValueError(f"knob {name!r} has no value and no baseline")
        v, kind = out[name], spec.get("type", "float")
        if kind == "float" and isinstance(v, (int, float)) and not isinstance(v, bool):
            v = float(v)
        elif kind == "int" and isinstance(v, float) and v.is_integer():
            v = int(v)
        ok = {"float": isinstance(v, float) and math.isfinite(v), "int": isinstance(v, int) and not isinstance(v, bool),
              "str": isinstance(v, str), "bool": isinstance(v, bool)}.get(kind)
        if ok is None:
            raise ValueError(f"knob {name!r}: unknown type {kind!r}")
        if not ok:
            raise ValueError(f"knob {name!r}={v!r} is not a finite {kind}")
        if "choices" in spec and v not in spec["choices"]:
            raise ValueError(f"knob {name!r}={v!r} not in {spec['choices']}")
        if "min" in spec and v < spec["min"] or "max" in spec and v > spec["max"]:
            raise ValueError(f"knob {name!r}={v!r} outside [{spec.get('min')}, {spec.get('max')}]")
        out[name] = v
    return out


def blocked_attrs(allowed):
    """FORBIDDEN_ATTRS plus every attribute name through which an allowed module exposes a module that is not
    allowed (fractions.operator, statistics.sys, ...), found by walking the live modules."""
    names, seen, todo = set(FORBIDDEN_ATTRS), set(), []
    for m in allowed:
        try:
            todo.append(importlib.import_module(m))
        except ImportError:
            pass
    while todo:
        mod = todo.pop()
        if id(mod) in seen:
            continue
        seen.add(id(mod))
        for n in dir(mod):
            v = getattr(mod, n, None)
            if isinstance(v, types.ModuleType):
                todo.append(v) if n in allowed else names.add(n)
    return names


def _is_module(mod, name):
    try:
        return (isinstance(getattr(importlib.import_module(mod), name, None), types.ModuleType)
                or importlib.util.find_spec(f"{mod}.{name}") is not None)
    except (ImportError, ValueError):  # find_spec raises for a parent that is not a package
        return False


def scan_source(src, allowed, blocked=None):
    """Problems found by the static scan of an agent program (empty list if none). A check, not a sandbox."""
    blocked = blocked_attrs(allowed) if blocked is None else blocked
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"syntax error line {e.lineno}: {e.msg}"]
    problems = []
    for node in ast.walk(tree):
        what = None
        if isinstance(node, ast.Import):
            what = next((f"import of {a.name!r}" for a in node.names if a.name not in allowed), None)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level or mod not in allowed:
                what = f"import from {mod or '.'!r}"
            else:
                what = next((f"import of {mod}.{a.name}" for a in node.names if a.name == "*"
                             or a.name.startswith(FORBIDDEN_ATTR_PREFIXES) or a.name in blocked
                             or _is_module(mod, a.name)), None)
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            what = f"use of {node.id!r}"
        elif isinstance(node, ast.Attribute) and (node.attr.startswith(FORBIDDEN_ATTR_PREFIXES) or node.attr in blocked):
            what = f"attribute {node.attr!r}"
        if what:
            problems.append(f"line {node.lineno}: {what} is not allowed")
    return problems


def load_program(path, func, tag):
    spec = importlib.util.spec_from_file_location(f"reactive_{tag}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, func, None)):
        raise ValueError(f"{Path(path).name} does not define {func}()")
    return mod


# ---------------------------------------------------------------- schedule

def decision_steps(total, n, every=1, schedule="front"):
    """Steps (1-based) at which a decision is asked, before that step runs. 'front' puts a fifth of the decisions
    evenly over the first 5 percent of the run and the rest evenly over the remainder, as OPAL does; 'uniform'
    spaces them evenly; a list of ints gives the steps. Snapped so that a decision follows an analysis call (step
    k*every + 1), none on step 1 (nothing to read yet) and none after total - every + 1 (it could not act)."""
    if isinstance(schedule, (list, tuple)):
        raw = [int(s) for s in schedule]
    elif n <= 0 or total <= 1:
        raw = []
    elif schedule == "uniform":
        raw = [round(total * (i + 1) / (n + 1)) for i in range(n)]
    elif schedule == "front":
        n_early = max(1, round(n * EARLY_SHARE))
        early_end = max(1, int(total * EARLY_FRACTION))
        raw = [round(early_end * (i + 1) / n_early) for i in range(n_early)]
        n_late = n - n_early
        raw += [early_end + round((total - early_end) * (i + 1) / (n_late + 1)) for i in range(n_late)]
    else:
        raise ValueError(f"schedule must be 'front', 'uniform' or a list of steps, got {schedule!r}")
    # a decision before step s reads s - 1 finished steps; snap that count up to the analysis cadence
    snapped = {-(-(max(s, 2) - 1) // every) * every + 1 for s in raw}
    return sorted(s for s in snapped if 2 <= s <= total - every + 1)


# ---------------------------------------------------------------- backends

class KeepBackend:
    """Never changes anything. A keep run must equal the baseline run."""
    name, spends = "keep", False

    def decide(self, run, n, text):
        return None


class MailboxBackend:
    """Writes mailbox/request-NNN.md and waits for mailbox/response-NNN.json. Whoever answers (Claude Code in
    another terminal or this session) edits workspace/policy.py and analysis.py first, then writes the response."""
    name, spends = "mailbox", False

    def __init__(self, timeout=None, poll=1.0):
        self.timeout, self.poll = timeout, poll

    def decide(self, run, n, text):
        resp = run.mailbox / f"response-{n:03d}.json"
        print(f"reactive_loop: decision {n} waiting; answer by writing {resp}", file=sys.stderr, flush=True)
        start = time.time()
        while not resp.exists():
            if self.timeout is not None and time.time() - start > self.timeout:
                return {"rationale": {"error": f"no response within {self.timeout} s; kept what was saved"}}
            time.sleep(self.poll)
        for _ in range(10):  # the writer may still be writing
            try:
                return {"rationale": json.loads(resp.read_text())}
            except json.JSONDecodeError as e:
                err = e
                time.sleep(0.5)
        return {"rationale": {"error": f"response is not JSON: {err}", "raw": resp.read_text()[:2000]}}


class ClaudeBackend:
    """Runs Claude Code headless in the workspace, one resumed conversation for the whole run. --restricted keeps
    its file tools inside the workspace (and reference/, when the adapter is shared), away from the run's records."""
    name, spends = "claude", True

    def __init__(self, binary="claude", model="claude-opus-5-5", effort="high", timeout=1800):
        self.binary, self.model, self.effort, self.timeout = binary, model, effort, timeout
        self.session = None

    def decide(self, run, n, text):
        cmd = [self.binary, "-p", text, "--output-format", "json", "--restricted", "--permission-mode", "acceptEdits",
               "--permission-prompts", "none", "--tools", "Read,Edit,Write,Glob,Grep",
               "--model", self.model, "--effort", self.effort]
        if (run.dir / "reference" / "task_source.py").exists():
            cmd += ["--add-dir", str(run.dir / "reference")]
        if self.session:
            cmd += ["--resume", self.session]
        if run.max_cost is not None:
            cmd += ["--max-budget-usd", f"{max(run.max_cost - run.cost, 0.01):.2f}"]
        try:
            p = subprocess.run(cmd, cwd=run.workspace, capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            return {"rationale": {"error": f"agent timed out after {self.timeout} s; kept what it wrote"}}
        try:
            out = json.loads(p.stdout)
        except json.JSONDecodeError:
            return {"rationale": {"error": f"agent exit {p.returncode}", "stderr": p.stderr[-2000:]}}
        self.session = out.get("session_id", self.session)
        return {"rationale": {"text": out.get("result", "")}, "cost": float(out.get("total_cost_usd") or 0.0),
                "error": out.get("is_error")}


# ---------------------------------------------------------------- the run

class Run:
    def __init__(self, task, backend, run_dir, decisions=None, schedule="front", every=1, trial=None,
                 max_cost=None, steps=None, validation_every=None, show_validation=False, share_code=False,
                 max_wakes=None, seed=0, prompt=None):
        self.task, self.backend = task, backend
        self.prompt = prompt or PROTOCOL_PATH
        self.total = int(steps or task.TOTAL_STEPS)
        self.trial = int(trial if trial is not None else task.TRIAL)
        self.max_cost, self.cost = max_cost, 0.0
        n = decisions if decisions is not None else max(1, min(20, self.total // 5))
        self.schedule = decision_steps(self.total, n, every, schedule)
        self.max_wakes = max_wakes if max_wakes is not None else len(self.schedule)
        self.allowed = ALLOWED_IMPORTS | set(task.EXTRA_IMPORTS)
        self.blocked = blocked_attrs(self.allowed)
        self.show_validation, self.share_code, self.validations = show_validation, share_code, []
        rng = random.Random(seed)
        self.val_steps = set()
        if task.validate and validation_every:
            s = rng.randint(1, validation_every)
            while s < self.total:
                self.val_steps.add(s)
                s += validation_every + rng.randint(-validation_every // 3, validation_every // 3)
        self.dir = Path(run_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{os.urandom(3).hex()}"
        self.workspace, self.mailbox, self.programs = self.dir / "workspace", self.dir / "mailbox", self.dir / "programs"
        for d in (self.workspace / "scratch", self.mailbox, self.programs, self.dir / "reference"):
            d.mkdir(parents=True, exist_ok=True)
        if share_code:
            shutil.copy(task.SOURCE, self.dir / "reference" / "task_source.py")
        (self.workspace / "policy.py").write_text(STARTING_POLICY.format(baseline=repr(task.BASELINE)))
        (self.workspace / "analysis.py").write_text(STARTING_ANALYSIS.format(every=every))
        (self.workspace / "PROTOCOL.md").write_text(self.protocol())
        (self.workspace / "NOTES.md").write_text("")
        self.history, self.events, self.reports, self.problems = [], [], [], []
        self.versions = []  # {"v", "step", "fallback", "trial_left", "fate", "policy_from", "state_before"}
        self.memory, self.state = {}, {}
        self.decisions_done, self.wakes, self.last_decision, self.decided = 0, 0, 0, set()
        self.prediction, self.notes_seen, self.step_secs, self.budget_logged = None, 0, {}, False
        self.policy = self.analysis = None
        self.install(step=0, initial=True)
        (self.dir / "run.json").write_text(json.dumps(self.config(), indent=1))

    def protocol(self):
        t = self.task
        table = "\n".join(f"  {k}: {json.dumps(v)}" for k, v in t.KNOBS.items())
        guard = ", or breaks the guard the person set," if t.GUARD else ""
        redo = " and the step is run again with it" if t.REDO_SAFE else ""
        if self.backend.name == "mailbox":
            resp = ('Each request names a response file. Write your rationale there as JSON with the keys "observed", '
                    '"changed", "prediction", "rules", after you have saved your program edits.')
        else:
            resp = "End your turn with the rationale as your final message."
        return Path(self.prompt).read_text().format(
            goal=t.GOAL, facts=(f"Facts from the person: {t.FACTS}" if t.FACTS else ""), total=self.total,
            score_key=t.SCORE_KEY, direction="higher" if t.HIGHER_IS_BETTER else "lower", knob_table=table,
            baseline=json.dumps(t.BASELINE), allowed=", ".join(sorted(self.allowed - {"__future__"})),
            trial=self.trial, guard_note=guard, redo_note=redo, response_note=resp)

    def config(self):
        return {"version": VERSION, "goal": self.task.GOAL, "task": str(self.task.SOURCE), "total_steps": self.total,
                "knobs": self.task.KNOBS, "baseline": self.task.BASELINE, "backend": self.backend.name,
                "decision_steps": self.schedule, "trial": self.trial, "max_cost_usd": self.max_cost,
                "validation_steps": len(self.val_steps), "locks": list(self.task.LOCKS)}

    def log(self, kind, **kw):
        ev = {"t": now(), "type": kind, **kw}
        self.events.append(ev)
        with open(self.dir / "events.jsonl", "a") as f:
            f.write(json.dumps(ev, default=str) + "\n")
        return ev

    # programs ------------------------------------------------------------
    def install(self, step, initial=False):
        """Compare workspace programs with the running ones and install what changed. Returns a short status."""
        cur = self.versions[-1]["v"] if self.versions else None
        files = ("policy.py", "analysis.py")
        running = {f: (self.programs / f"v{cur:03d}" / f).read_text() for f in files} if cur is not None else {}
        for f, text in running.items():
            if not (self.workspace / f).exists():  # deleted by the agent: put the running one back
                (self.workspace / f).write_text(text)
                self.problems.append(f"{f} was missing from the workspace; the running version was put back")
        ws = {f: (self.workspace / f).read_text() for f in files}
        changed = [f for f in ws if ws[f] != running.get(f)]
        if not changed:
            return "kept"
        for f in changed:
            bad = scan_source(ws[f], self.allowed, self.blocked)
            if bad:
                self.problems.append(f"{f} not installed, static scan: " + "; ".join(bad[:8]))
                self.log("rejected", step=step, file=f, problems=bad)
                return "rejected"
        v = 0 if cur is None else cur + 1
        vdir = self.programs / f"v{v:03d}"
        vdir.mkdir()
        for f in ws:
            (vdir / f).write_text(ws[f])
        try:
            pol = load_program(vdir / "policy.py", "propose", f"policy_v{v}") if "policy.py" in changed else self.policy
            ana = load_program(vdir / "analysis.py", "analyze", f"analysis_v{v}") if "analysis.py" in changed else self.analysis
        except Exception as e:
            shutil.rmtree(vdir)
            self.problems.append(f"v{v:03d} not installed, import failed: {e!r}\n{traceback.format_exc(limit=3)}")
            self.log("rejected", step=step, error=repr(e))
            return "rejected"
        policy_new = "policy.py" in changed and not initial
        prev = self.versions[-1] if self.versions else None
        if policy_new:
            entry = {"fallback": self.good_version(), "trial_left": self.trial, "policy_from": v,
                     "state_before": jcopy(self.state)}
        elif prev is None:
            entry = {"fallback": None, "trial_left": 0, "policy_from": 0, "state_before": {}}
        else:  # analysis only: the policy, its trial and its fallback carry on
            entry = {k: prev[k] for k in ("fallback", "trial_left", "policy_from", "state_before")}
        if prev is not None and prev["fate"] == "running":
            prev["fate"] = "replaced"
        self.versions.append({"v": v, "step": step, "fate": "running", **entry})
        self.policy, self.analysis = pol, ana
        self.log("installed", step=step, v=v, changed=changed)
        return f"installed v{v:03d} ({', '.join(changed)})"

    def good_version(self):
        """The newest version whose policy is past its trial and was not rolled back."""
        for ver in reversed(self.versions):
            if ver["trial_left"] == 0 and ver["fate"] != "rolled back":
                return ver["v"]
        return 0

    def rollback(self, step, why):
        bad = self.versions[-1]
        bad["fate"] = "rolled back"
        back = bad["fallback"] if bad["fallback"] is not None else 0
        vdir = self.programs / f"v{back:03d}"
        self.policy = load_program(vdir / "policy.py", "propose", f"policy_v{back}_r{step}_{len(self.versions)}")
        self.analysis = load_program(vdir / "analysis.py", "analyze", f"analysis_v{back}_r{step}_{len(self.versions)}")
        self.state = jcopy(bad["state_before"])
        for f in ("policy.py", "analysis.py"):
            shutil.copy(vdir / f, self.workspace / f)
        nv = bad["v"] + 1
        shutil.copytree(vdir, self.programs / f"v{nv:03d}")
        restored = self.versions[back]
        self.versions.append({"v": nv, "step": step, "fallback": restored["fallback"], "trial_left": 0,
                              "fate": "running", "policy_from": restored["policy_from"],
                              "state_before": restored["state_before"], "restores": back})
        self.problems.append(f"step {step}: v{bad['v']:03d} rolled back to v{back:03d} (now v{nv:03d}): {why}")
        self.log("rollback", step=step, bad=bad["v"], restored=back, as_version=nv, why=why)

    def propose(self, step):
        params = self.policy.propose(step, jcopy(self.history), self.state)
        params = check_params(params, self.task.KNOBS, self.task.BASELINE)
        self.state = jcopy(self.state)
        return params

    # decisions -----------------------------------------------------------
    def request(self, n, step, reason):
        since = [h for h in self.history if h["step"] > self.last_decision]
        base = self.task.BASELINE
        rows = []
        for h in since[-60:]:
            diff = {k: v for k, v in h["params"].items() if base.get(k) != v}
            extra = {k: v for k, v in (h["obs"] or {}).items()
                     if k != self.task.SCORE_KEY and isinstance(v, (int, float, str, bool))}
            rows.append(f"{h['step']} | v{h['version']:03d} | {h['score']} | {json.dumps(diff)} | {json.dumps(extra)[:200]}"
                        + (f" | ERROR {h['error'][:200]}" if h["error"] else ""))
        cur = self.versions[-1]
        lines = [f"DECISION {n} before step {step} of {self.total} ({reason}). Scheduled decisions left after this "
                 f"one: {len([s for s in self.schedule if s > step])}. Agent cost so far: ${self.cost:.2f}"
                 + (f" of ${self.max_cost:.2f}." if self.max_cost is not None else "."),
                 f"Running version: v{cur['v']:03d}" + (f", on trial for {cur['trial_left']} more steps." if cur["trial_left"] else "."),
                 "", "Steps since your last decision (step | version | score | params different from baseline | other obs):"]
        lines += rows or ["(none)"]
        reps = [r for r in self.reports if r["step"] > self.last_decision][-20:]
        lines += ["", "Analysis reports:"] + ([json.dumps(r) for r in reps] or ["(none)"])
        lines += ["", "Errors, rejections and rollbacks:"] + (self.problems or ["(none)"])
        if self.show_validation:
            vals = [e for e in self.validations if e["step"] > self.last_decision]
            lines += ["", "Validation:"] + ([json.dumps(e["result"]) for e in vals] or ["(none)"])
        if self.step_secs:
            lines += ["", "Seconds per step by version: "
                      + json.dumps({f"v{k:03d}": round(sum(v) / len(v), 3) for k, v in self.step_secs.items()})]
        if self.prediction:
            lines += ["", f"Your previous prediction: {self.prediction}"]
        notes = self.read_notes()
        if notes:
            lines += ["", f"Note from the person running this: {notes}"]
        if n == 1:
            lines += ["", f"Read {self.workspace / 'PROTOCOL.md'} first. Your programs are policy.py and analysis.py in "
                      f"{self.workspace}." + (f" The task adapter is in {self.dir / 'reference'}." if self.share_code else "")]
        if self.backend.name == "mailbox":
            lines += ["", f"Write your rationale JSON to {self.mailbox / f'response-{n:03d}.json'} after saving edits."]
        self.problems = []
        return "\n".join(lines)

    def read_notes(self):
        p = self.dir / "notes.txt"
        if not p.exists():
            return ""
        text = p.read_text()
        new, self.notes_seen = text[self.notes_seen:], len(text)
        return new.strip()

    def decide(self, step, reason):
        self.decided.add(step)
        if self.backend.spends and self.max_cost is not None and self.cost >= self.max_cost:
            if not self.budget_logged:
                self.log("budget_reached", step=step, cost=self.cost)
                self.budget_logged = True
            return
        n = self.decisions_done + 1
        text = self.request(n, step, reason)
        write_atomic(self.mailbox / f"request-{n:03d}.md", text)
        start = time.time()
        out = self.backend.decide(self, n, text) or {"rationale": {"kept": "keep backend"}}
        self.cost += float(out.get("cost") or 0.0)
        status = self.install(step)
        rat = out.get("rationale", {})
        rat = rat if isinstance(rat, dict) else {"text": str(rat)}
        self.prediction = rat.get("prediction") or (str(rat.get("text", ""))[-1500:] or None)
        self.decisions_done, self.last_decision = n, step - 1
        self.log("decision", n=n, step=step, reason=reason, status=status, rationale=rat, cost=self.cost,
                 seconds=round(time.time() - start, 1))

    # main loop -----------------------------------------------------------
    def run(self):
        with held_locks(self.task.LOCKS, f"reactive_loop run {self.dir.name}") as locks:
            self.log("start", **self.config())
            self.loop(locks)
            return self.finish()

    def loop(self, locks):
        t, wake = self.task, None
        sched = set(self.schedule)
        step = 1
        while step <= self.total:
            locks.renew()
            if step in sched and step not in self.decided:
                self.decide(step, "scheduled")
            elif wake and self.wakes < self.max_wakes and step not in self.decided:
                self.wakes += 1
                self.decide(step, f"wake: {wake}")
            wake = None
            cur = self.versions[-1]
            on_trial = cur["trial_left"] > 0
            try:
                params, perr = self.propose(step), None
            except Exception as e:
                params, perr = None, f"propose failed: {e!r}"
            if perr:
                if cur["policy_from"] == 0 and cur["fallback"] is None:
                    raise SystemExit(f"reactive_loop: the starting policy failed at step {step}: {perr}")
                self.rollback(step, perr)
                wake = "rollback"
                continue
            start = time.time()
            try:
                obs, err = t.run_step(step, dict(params)), None
            except Exception as e:
                obs, err = None, f"run_step failed: {e!r}\n{traceback.format_exc(limit=4)}"
            secs = time.time() - start
            if err and cur["policy_from"] == 0 and cur["fallback"] is None:
                raise SystemExit(f"reactive_loop: the task failed at step {step} with baseline settings, so the "
                                 f"task adapter is broken, not the policy:\n{err}")
            score = None
            if obs is not None:
                try:
                    obs = jcopy(obs)
                    score = float(obs[t.SCORE_KEY])
                except Exception as e:
                    err = f"observation unusable: {e!r}"
            self.step_secs.setdefault(cur["policy_from"], []).append(secs)
            rec = {"step": step, "version": cur["v"], "params": params, "score": score, "obs": obs, "error": err}
            if err and t.REDO_SAFE:
                self.log("step_failed", **rec)
                self.rollback(step, err.splitlines()[0])
                wake = "rollback"
                continue
            self.history.append(rec)
            self.log("step", **rec)
            if err:
                self.rollback(step, err.splitlines()[0])
                wake = "rollback"
            else:
                if score is not None and not math.isfinite(score):
                    wake = "non-finite score"
                if on_trial and t.GUARD:
                    why = t.GUARD(jcopy(obs), dict(params))
                    if why:
                        self.rollback(step, f"guard: {why}")
                        wake = "rollback"
                if self.versions[-1] is cur and on_trial:
                    cur["trial_left"] -= 1
                    if cur["trial_left"] == 0:
                        cur["fate"] = "passed"
                        self.log("trial_passed", step=step, v=cur["v"])
            every = getattr(self.analysis, "EVERY", 1)
            if not isinstance(every, int) or isinstance(every, bool) or every < 1:
                self.problems.append(f"analysis EVERY={every!r} is not an int >= 1; using 1")
                self.analysis.EVERY = every = 1
            if step % every == 0:
                try:
                    out = self.analysis.analyze(jcopy(self.history), self.memory)
                    if out:
                        out = jcopy(out)
                        if "report" in out:
                            self.reports.append({"step": step, "report": out["report"]})
                        wake = wake or out.get("wake")
                except Exception as e:
                    self.problems.append(f"step {step}: analysis failed: {e!r}")
            if step in self.val_steps:  # kept out of events.jsonl, which the agent might read
                try:
                    result = jcopy(t.validate(dict(params)))
                except Exception as e:
                    result = {"error": repr(e)}
                self.validations.append({"step": step, "result": result})
                with open(self.dir / "heldout.jsonl", "a") as f:
                    f.write(json.dumps({"t": now(), "step": step, "result": result}) + "\n")
            step += 1

    def finish(self):
        t = self.task
        final = self.history[-1]["params"] if self.history else t.BASELINE
        res = {"goal": t.GOAL, "backend": self.backend.name, "total_steps": self.total, "cost_usd": round(self.cost, 4),
               "decisions": self.decisions_done, "wakes": self.wakes, "versions": self.versions,
               "scores": [h["score"] for h in self.history], "params": [h["params"] for h in self.history],
               "final_params": final, "summary": summarize([h["score"] for h in self.history], t.HIGHER_IS_BETTER)}
        try:  # a failure here must not cost the run its result.json
            res["final_validation"] = jcopy(t.validate(dict(final))) if t.validate else None
        except Exception as e:
            res["final_validation"] = {"error": repr(e)}
        try:
            hp = held_out(t, self.policy.propose, self.history, jcopy(self.state))
        except Exception as e:
            hp = {"error": repr(e), "summary": {}}
        if hp:
            res["held_out_policy"] = hp
        (self.dir / "result.json").write_text(json.dumps(res, indent=1, default=str))
        self.log("finish", summary=res["summary"], final_validation=res.get("final_validation"),
                 held_out_policy=(hp or {}).get("summary"))
        (self.dir / "report.md").write_text(report_md(self.dir))
        print(f"reactive_loop: run folder {self.dir}", file=sys.stderr)
        return res


def held_out(task, propose, history, state):
    """The final programs on HOLDOUT_STEPS steps after TOTAL_STEPS that no run step reads, with no decisions: how
    the adaptive policy itself does on data the agent never saw. None if the task defines no held-out steps."""
    n = int(getattr(task, "HOLDOUT_STEPS", 0) or 0)
    if not n:
        return None
    hist, scores, errors = jcopy(history), [], 0
    for step in range(task.TOTAL_STEPS + 1, task.TOTAL_STEPS + n + 1):
        try:
            params = check_params(propose(step, jcopy(hist), state), task.KNOBS, task.BASELINE)
        except Exception:
            params, errors = dict(task.BASELINE), errors + 1
        obs = jcopy(task.run_step(step, dict(params)))
        hist.append({"step": step, "version": -1, "params": params, "score": float(obs[task.SCORE_KEY]),
                     "obs": obs, "error": None})
        scores.append(hist[-1]["score"])
    return {"summary": summarize(scores, task.HIGHER_IS_BETTER), "scores": scores, "policy_errors_to_baseline": errors}


def baseline_run(task, steps=None):
    """The process exactly as it runs without the harness: baseline settings at every step."""
    total = int(steps or task.TOTAL_STEPS)
    out = {"goal": task.GOAL, "backend": "none (baseline)", "total_steps": total, "scores": [], "params": []}
    with held_locks(task.LOCKS, "reactive_loop baseline") as locks:
        for step in range(1, total + 1):
            locks.renew()
            obs = jcopy(task.run_step(step, dict(task.BASELINE)))
            out["scores"].append(float(obs[task.SCORE_KEY]))
            out["params"].append(dict(task.BASELINE))
        out["summary"] = summarize(out["scores"], task.HIGHER_IS_BETTER)
        out["final_params"] = dict(task.BASELINE)
        if task.validate:
            out["final_validation"] = jcopy(task.validate(dict(task.BASELINE)))
        hp = held_out(task, lambda step, history, state: dict(task.BASELINE), [], {})
        if hp:
            out["held_out_policy"] = hp
    return out


# ---------------------------------------------------------------- CLI

def make_backend(a):
    if a.backend == "keep":
        return KeepBackend()
    if a.backend == "mailbox":
        return MailboxBackend(timeout=a.timeout)
    if a.backend == "claude":
        return ClaudeBackend(binary=a.claude_bin, model=a.model, effort=a.effort, timeout=a.timeout or 1800)
    raise SystemExit(f"unknown backend {a.backend!r}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="reactive_loop", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a task with an agent in the loop")
    r.add_argument("task")
    r.add_argument("--backend", default="keep", choices=["keep", "mailbox", "claude"])
    r.add_argument("--decisions", type=int)
    r.add_argument("--schedule", default="front", help="front, uniform, or comma-separated steps")
    r.add_argument("--every", type=int, default=1, help="analysis cadence in steps")
    r.add_argument("--trial", type=int)
    r.add_argument("--steps", type=int, help="override TOTAL_STEPS (smoke tests)")
    r.add_argument("--max-cost-usd", type=float)
    r.add_argument("--max-wakes", type=int)
    r.add_argument("--validation-every", type=int)
    r.add_argument("--show-validation", action="store_true", help="show held-out results to the agent")
    r.add_argument("--share-code", action="store_true", help="show the agent a copy of the task adapter")
    r.add_argument("--run-dir", default="reactive_runs")
    r.add_argument("--timeout", type=float)
    r.add_argument("--model", default="claude-opus-5-5")
    r.add_argument("--effort", default="high")
    r.add_argument("--claude-bin", default="claude")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--prompt", help="your own protocol template (default: protocol.md beside this file)")
    b = sub.add_parser("baseline", help="run the task with baseline settings, no harness")
    b.add_argument("task")
    b.add_argument("--steps", type=int)
    b.add_argument("--out")
    c = sub.add_parser("check", help="free identity check: baseline run vs keep run, step for step")
    c.add_argument("task")
    c.add_argument("--steps", type=int)
    c.add_argument("--score-tol", type=float, default=0.0)
    c.add_argument("--run-dir", default="reactive_runs")
    e = sub.add_parser("estimate", help="waiting time and cost before a run")
    e.add_argument("--total-steps", type=int, required=True)
    e.add_argument("--sec-per-step", type=float, required=True)
    e.add_argument("--decisions", type=int, default=20)
    e.add_argument("--sec-per-decision", type=float, default=40.0)
    e.add_argument("--usd-per-decision", type=float)
    s = sub.add_parser("show", help="one line per decision")
    s.add_argument("run")
    y = sub.add_parser("say", help="leave a note for the agent's next decision")
    y.add_argument("run")
    y.add_argument("note")
    m = sub.add_parser("compare", help="two runs or result.json files side by side")
    m.add_argument("a")
    m.add_argument("b")
    a = ap.parse_args(argv)

    if a.cmd == "run":
        task = load_task(a.task)
        if a.max_cost_usd is not None and a.backend != "claude":
            print("reactive_loop: --max-cost-usd applies only to --backend claude; ignored", file=sys.stderr)
        sched = [int(x) for x in a.schedule.split(",")] if a.schedule[0].isdigit() else a.schedule
        run = Run(task, make_backend(a), a.run_dir, decisions=a.decisions, schedule=sched, every=a.every,
                  trial=a.trial, max_cost=a.max_cost_usd, steps=a.steps, validation_every=a.validation_every,
                  show_validation=a.show_validation, share_code=a.share_code, max_wakes=a.max_wakes, seed=a.seed,
                  prompt=a.prompt)
        res = run.run()
        print(json.dumps({"run": str(run.dir), "summary": res["summary"], "final_params": res["final_params"],
                          "final_validation": res.get("final_validation"),
                          "held_out_policy": (res.get("held_out_policy") or {}).get("summary"),
                          "cost_usd": res["cost_usd"]}, indent=1))
    elif a.cmd == "baseline":
        res = baseline_run(load_task(a.task), a.steps)
        text = json.dumps(res, indent=1)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(text)
        else:
            print(text)
    elif a.cmd == "check":
        base = baseline_run(load_task(a.task), a.steps)
        res = Run(load_task(a.task), KeepBackend(), a.run_dir, steps=a.steps).run()  # fresh module state
        bad = [i + 1 for i, (p, q) in enumerate(zip(base["params"], res["params"])) if p != q]
        bad += [i + 1 for i, (x, y) in enumerate(zip(base["scores"], res["scores"]))
                if y is None or abs(x - y) > a.score_tol]
        bad += [] if len(base["scores"]) == len(res["scores"]) else [-1]
        bad += [] if base.get("held_out_policy") == res.get("held_out_policy") else [-2]
        print(f"baseline summary {json.dumps(base['summary'])}\nkeep run summary {json.dumps(res['summary'])}")
        if bad:
            print(f"MISMATCH at steps {sorted(set(bad))[:20]} (-1: a different number of steps; -2: held-out steps "
                  "differ). Fix the task adapter (hidden state, randomness, caching) before any agent run.")
            return 1
        print(f"OK: {len(base['scores'])} steps, params identical, scores within {a.score_tol}.")
    elif a.cmd == "estimate":
        print("\n".join(estimate(a.total_steps, a.sec_per_step, a.decisions, a.sec_per_decision, a.usd_per_decision)))
    elif a.cmd == "show":
        print("\n".join(show_lines(a.run)))
    elif a.cmd == "say":
        with open(Path(a.run) / "notes.txt", "a") as f:
            f.write(a.note.strip() + "\n")
        print("noted; the agent sees it at its next decision")
    elif a.cmd == "compare":
        ra, rb = load_result(a.a), load_result(a.b)
        ra["held_out_policy"] = (ra.get("held_out_policy") or {}).get("summary")
        rb["held_out_policy"] = (rb.get("held_out_policy") or {}).get("summary")
        for k in ("backend", "total_steps", "decisions", "cost_usd", "summary", "held_out_policy", "final_validation",
                  "final_params"):
            print(f"{k:>18}: {json.dumps(ra.get(k))}\n{'':>18}  {json.dumps(rb.get(k))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
