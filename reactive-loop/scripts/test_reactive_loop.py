"""Tests for reactive_loop. Stdlib only, no agent, no cost: python3 -m unittest discover -s scripts -v"""
import io
import json
import os
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reactive_loop as rl  # noqa: E402

TOY = HERE.parent / "examples" / "toy_task.py"

TRACKING_POLICY = '''
def propose(step, history, state):
    x = state.get("x", 0.0)
    if history:
        last = history[-1]
        x = last["params"]["x"] - 0.5 * last["obs"]["error_sign"] * min(2.0, abs(last["score"]) ** 0.5 + 0.1)
    x = max(-10.0, min(10.0, x))
    state["x"] = x
    return {"x": x}
'''


def quiet(fn, *a, **kw):
    with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()) as out:
        res = fn(*a, **kw)
    return res, out.getvalue()


class Responder(threading.Thread):
    """Answers mailbox requests: answer(n, run) edits the workspace, then the response JSON is written."""

    def __init__(self, run, answer):
        super().__init__(daemon=True)
        self.run_, self.answer, self.stop, self.requests = run, answer, False, {}

    def run(self):
        n = 1
        while not self.stop:
            req = self.run_.mailbox / f"request-{n:03d}.md"
            if req.exists():
                self.requests[n] = req.read_text()
                rat = self.answer(n, self.run_) or {}
                rat.setdefault("observed", f"decision {n}")
                rat.setdefault("prediction", f"prediction {n}")
                (self.run_.mailbox / f"response-{n:03d}.json").write_text(json.dumps(rat))
                n += 1
            time.sleep(0.005)


def run_with(task_path, answer, tmp, **kw):
    task = rl.load_task(task_path)
    run = rl.Run(task, rl.MailboxBackend(poll=0.005), tmp, **kw)
    resp = Responder(run, answer)
    resp.start()
    try:
        res, _ = quiet(run.run)
    finally:
        resp.stop = True
    return run, res, resp


def write_task(tmp, body):
    p = Path(tmp) / f"task_{abs(hash(body)) % 10**8}.py"
    p.write_text(textwrap.dedent(body))
    return p


def write_policy(run, src):
    (run.workspace / "policy.py").write_text(textwrap.dedent(src))


class Params(unittest.TestCase):
    knobs = {"x": {"type": "float", "min": -1, "max": 1}, "n": {"type": "int", "min": 0, "max": 5},
             "m": {"type": "str", "choices": ["a", "b"]}}
    base = {"x": 0.0, "n": 1, "m": "a"}

    def test_fills_and_normalises(self):
        self.assertEqual(rl.check_params({"x": 1, "n": 2.0}, self.knobs, self.base), {"x": 1.0, "n": 2, "m": "a"})

    def test_rejects(self):
        for bad in ({"y": 1}, {"x": 2.0}, {"n": 1.5}, {"m": "c"}, {"x": float("nan")}, {"n": True}, [1]):
            with self.assertRaises(ValueError, msg=bad):
                rl.check_params(bad, self.knobs, self.base)


class Scan(unittest.TestCase):
    def test_starting_programs_pass(self):
        self.assertEqual(rl.scan_source(rl.STARTING_POLICY.format(baseline="{}"), rl.ALLOWED_IMPORTS), [])
        self.assertEqual(rl.scan_source(rl.STARTING_ANALYSIS.format(every=1), rl.ALLOWED_IMPORTS), [])
        self.assertEqual(rl.scan_source(TRACKING_POLICY, rl.ALLOWED_IMPORTS), [])
        for ok in ("import statistics\nstatistics.random.random()", "import random\nrandom.Random(1).random()",
                   "from statistics import fmean, linear_regression", "from collections import namedtuple"):
            self.assertEqual(rl.scan_source(ok, rl.ALLOWED_IMPORTS), [], msg=ok)

    def test_rejects_reach_outs(self):
        for src in ("import os", "from subprocess import run", "open('x')", "import random\nrandom._os",
                    "import statistics\nstatistics.sys", "getattr(1, 'a')", "x.__class__", "from . import y",
                    "type(1)", "import json\njson.codecs.open", "def f(:", "import json.tool as t",
                    "from json import tool", "import fractions\nfractions.operator.attrgetter('x')(1)",
                    "from random import _os", "from collections import _sys", "from statistics import *",
                    "import random\nrandom.Random.__init__", "from json import decoder", "from collections import abc",
                    "g = (i for i in [1])\nb = g.gi_frame.f_builtins", "def f():\n    pass\nf.func_globals",
                    "try:\n    1/0\nexcept Exception as e:\n    e.with_traceback(None).tb_frame"):
            self.assertTrue(rl.scan_source(src, rl.ALLOWED_IMPORTS), msg=src)


class Schedule(unittest.TestCase):
    def test_front_loads_a_fifth_early(self):
        s = rl.decision_steps(1000, 20)
        self.assertEqual(len(s), 20)
        self.assertEqual(len([x for x in s if x <= 50]), 4)
        self.assertTrue(all(2 <= x <= 1000 for x in s))

    def test_uniform_and_list_and_cadence(self):
        self.assertEqual(rl.decision_steps(100, 4, schedule="uniform"), [20, 40, 60, 80])
        self.assertEqual(rl.decision_steps(100, 0, schedule=[1, 50, 100]), [2, 50, 100])
        self.assertEqual(rl.decision_steps(100, 0, every=10, schedule=[1, 15, 99]), [11, 21])
        self.assertEqual(rl.decision_steps(1, 5), [])
        self.assertEqual(rl.decision_steps(100, 1), [5])  # one decision falls early, as in OPAL

    def test_estimate_caps_waiting(self):
        lines = rl.estimate(100, 1.0, 20, sec_per_decision=40)
        self.assertIn("within 4x the run: 10", lines[2])


class Identity(unittest.TestCase):
    def test_keep_matches_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = quiet(rl.main, ["check", str(TOY), "--run-dir", tmp])
            self.assertEqual(code, 0, out)
            self.assertIn("OK: 60 steps", out)

    def test_hidden_state_is_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_task(tmp, '''
                GOAL = "g"; TOTAL_STEPS = 10; KNOBS = {"x": {"type": "float"}}; BASELINE = {"x": 0.0}
                CALLS = [0]
                def run_step(step, params):
                    CALLS[0] += 1
                    return {"score": float(CALLS[0] > 15)}
                ''')
            code, out = quiet(rl.main, ["check", str(p), "--run-dir", tmp])
            self.assertEqual(code, 0, out)  # a fresh module per run: the counter restarts
            p2 = write_task(tmp, '''
                import time
                GOAL = "g"; TOTAL_STEPS = 10; KNOBS = {"x": {"type": "float"}}; BASELINE = {"x": 0.0}
                def run_step(step, params):
                    return {"score": time.perf_counter()}
                ''')
            code, out = quiet(rl.main, ["check", str(p2), "--run-dir", tmp])
            self.assertEqual(code, 1)
            self.assertIn("MISMATCH", out)


class Mailbox(unittest.TestCase):
    def test_agent_policy_installs_and_helps(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = rl.baseline_run(rl.load_task(TOY))

            def answer(n, run):
                if n == 1:
                    write_policy(run, TRACKING_POLICY)
                    return {"changed": "tracking policy"}
            run, res, resp = run_with(TOY, answer, tmp, decisions=5)
            self.assertIn("Read ", resp.requests[1])
            self.assertIn("prediction 1", resp.requests[2])
            self.assertEqual([v["fate"] for v in res["versions"]][:2], ["replaced", "passed"])
            self.assertGreater(res["summary"]["mean"], base["summary"]["mean"] + 1.0)
            self.assertGreater(res["final_validation"]["held_out_mean"], base["final_validation"]["held_out_mean"])
            self.assertTrue((run.programs / "v001" / "policy.py").exists())
            self.assertNotIn("Validation:", resp.requests[2])
            lines = rl.show_lines(run.dir)
            self.assertTrue(lines[0].startswith("d001"))
            self.assertIn("installed v001", lines[0])
            self.assertTrue((run.dir / "report.md").read_text().startswith("# Reactive run"))

    def test_raising_policy_rolls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            def answer(n, run):
                if n == 1:
                    write_policy(run, "def propose(step, history, state):\n    raise RuntimeError('boom')\n")
            run, res, resp = run_with(TOY, answer, tmp, decisions=3)
            fates = [v["fate"] for v in res["versions"]]
            self.assertIn("rolled back", fates)
            self.assertEqual(len(res["scores"]), 60)
            self.assertIn("boom", resp.requests[2])
            self.assertEqual(res["final_params"], {"x": 0.0, "mode": "plain"})

    def test_invalid_proposal_and_scan_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            def answer(n, run):
                if n == 1:
                    write_policy(run, "def propose(step, history, state):\n    return {'x': 99.0}\n")
                if n == 2:
                    write_policy(run, "import os\ndef propose(step, history, state):\n    return {}\n")
            run, res, resp = run_with(TOY, answer, tmp, decisions=4)
            self.assertIn("outside", resp.requests[2])
            self.assertIn("static scan", resp.requests[3])
            self.assertFalse(any("import os" in (run.programs / d / "policy.py").read_text()
                                 for d in os.listdir(run.programs)))

    def test_guard_rolls_back_during_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_task(tmp, TOY.read_text()
                           + "\ndef GUARD(obs, params):\n    return 'too far' if obs['score'] < -20 else None\n")

            def answer(n, run):
                if n == 1:
                    write_policy(run, "def propose(step, history, state):\n    return {'x': -10.0}\n")
            run, res, resp = run_with(p, answer, tmp, decisions=3)
            self.assertIn("guard: too far", resp.requests[2])
            self.assertEqual(sum(1 for x in res["params"] if x["x"] == -10.0), 1)

    def test_redo_safe_reruns_failed_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = TOY.read_text().replace('def run_step(step, params):\n',
                                          'def run_step(step, params):\n    if params["x"] > 8:\n'
                                          '        raise ValueError("encoder rejected x")\n')
            p = write_task(tmp, src)

            def answer(n, run):
                if n == 1:
                    write_policy(run, "def propose(step, history, state):\n    return {'x': 9.0}\n")
            run, res, resp = run_with(p, answer, tmp, decisions=3)
            self.assertEqual(len(res["scores"]), 60)
            self.assertNotIn(9.0, [x["x"] for x in res["params"]])
            self.assertIn("encoder rejected x", resp.requests[2])

    def test_baseline_failure_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_task(tmp, '''
                GOAL = "g"; TOTAL_STEPS = 5; KNOBS = {"x": {"type": "float"}}; BASELINE = {"x": 0.0}
                def run_step(step, params):
                    raise OSError("missing file")
                ''')
            run = rl.Run(rl.load_task(p), rl.KeepBackend(), tmp)
            with self.assertRaises(SystemExit) as cm:
                quiet(run.run)
            self.assertIn("task adapter is broken", str(cm.exception))

    def test_wake_note_and_analysis_only_change_keeps_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            woke = '''
                EVERY = 1
                def analyze(history, memory):
                    if history[-1]["step"] == 7 and not memory.get("done"):
                        memory["done"] = True
                        return {"wake": "step seven", "report": {"seven": True}}
                    return None
                '''

            def answer(n, run):
                if n == 1:
                    write_policy(run, TRACKING_POLICY)
                    (run.workspace / "analysis.py").write_text(textwrap.dedent(woke))
                    (run.dir / "notes.txt").write_text("please look at step seven\n")
            run, res, resp = run_with(TOY, answer, tmp, decisions=1, schedule=[4], trial=10)
            self.assertIn("wake: step seven", resp.requests[2])
            self.assertIn("please look at step seven", resp.requests[2])
            self.assertIn('"seven": true', resp.requests[2])
            reasons = [e["reason"] for e in rl.read_events(run.dir) if e["type"] == "decision"]
            self.assertEqual(reasons, ["scheduled", "wake: step seven"])

    def test_validation_hidden_unless_shown(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, res, resp = run_with(TOY, lambda n, r: None, tmp, decisions=3, validation_every=10)
            self.assertFalse(any(e["type"] == "validation" for e in rl.read_events(run.dir)))
            self.assertTrue((run.dir / "heldout.jsonl").read_text().strip())
            self.assertFalse(any("held_out" in t for t in resp.requests.values()))
            run, res, resp = run_with(TOY, lambda n, r: None, tmp, decisions=3, validation_every=10,
                                      show_validation=True)
            self.assertTrue(any("held_out" in t for t in resp.requests.values()))


class CheckerFindings(unittest.TestCase):
    def test_zero_cost_cap_does_not_silence_mailbox(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, res, resp = run_with(TOY, lambda n, r: None, tmp, decisions=3, max_cost=0.0)
            self.assertEqual(res["decisions"], 3)

    def test_non_object_response_and_deleted_file_and_bad_every(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = rl.Run(rl.load_task(TOY), rl.MailboxBackend(poll=0.005), tmp, decisions=3)

            def responder():
                for n in (1, 2, 3):
                    while not (run.mailbox / f"request-{n:03d}.md").exists():
                        time.sleep(0.005)
                    if n == 1:
                        (run.workspace / "policy.py").unlink()
                        (run.workspace / "analysis.py").write_text(
                            "EVERY = 'often'\ndef analyze(h, m):\n    return None\n")
                    (run.mailbox / f"response-{n:03d}.json").write_text('"kept"')
            threading.Thread(target=responder, daemon=True).start()
            res, _ = quiet(run.run)
            self.assertEqual(len(res["scores"]), 60)
            req2 = (run.mailbox / "request-002.md").read_text()
            self.assertIn("policy.py was missing", req2)
            self.assertIn("EVERY='often'", req2)
            decisions = [e for e in rl.read_events(run.dir) if e["type"] == "decision"]
            self.assertEqual(decisions[-1]["rationale"], {"text": "kept"})

    def test_held_out_runs_the_final_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = rl.baseline_run(rl.load_task(TOY))

            def answer(n, run):
                if n == 1:
                    write_policy(run, TRACKING_POLICY)
            run, res, resp = run_with(TOY, answer, tmp, decisions=3)
            self.assertEqual(len(res["held_out_policy"]["scores"]), 20)
            self.assertGreater(res["held_out_policy"]["summary"]["mean"], base["held_out_policy"]["summary"]["mean"])
            self.assertFalse(any("held_out" in t for t in resp.requests.values()))

    def test_failing_validate_and_held_out_still_write_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_task(tmp, TOY.read_text().replace(
                'def run_step(step, params):\n', 'def run_step(step, params):\n    if step > 60:\n'
                '        raise OSError("no data")\n') + "\ndef validate(params):\n    raise RuntimeError('v')\n")
            run = rl.Run(rl.load_task(p), rl.KeepBackend(), tmp)
            res, _ = quiet(run.run)
            self.assertIn("RuntimeError", res["final_validation"]["error"])
            self.assertIn("OSError", res["held_out_policy"]["error"])
            self.assertTrue((run.dir / "result.json").exists() and (run.dir / "report.md").exists())


LOCK_TASK = '''
import os
from pathlib import Path
GOAL = "g"; TOTAL_STEPS = 6; KNOBS = {"x": {"type": "float"}}; BASELINE = {"x": 0.0}
LOCKS = ["gpu"]
FAIL_AT = int(os.environ.get("TEST_FAIL_AT", "0"))
def run_step(step, params):
    d = os.environ.get("REACTIVE_LOCK_DIR")
    held = (Path(d) / "gpu.lock").exists() if d else True
    if step == FAIL_AT:
        raise OSError("boom")
    return {"score": float(held)}
'''

LOCK_TOOL = '''
import sys
from pathlib import Path
log = Path(sys.argv[1]); verb = sys.argv[2]
with open(log, "a") as f:
    f.write(" ".join(sys.argv[2:]) + "\\n")
sys.exit(1 if Path(str(log) + "." + verb + ".fail").exists() else 0)
'''


class Locks(unittest.TestCase):
    def test_file_lock_held_during_run_and_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_task(tmp, LOCK_TASK)
            with mock.patch.dict(os.environ, {"REACTIVE_LOCK_DIR": f"{tmp}/locks"}):
                res = quiet(rl.Run(rl.load_task(p), rl.KeepBackend(), tmp).run)[0]
                self.assertEqual(res["scores"], [1.0] * 6)
                self.assertFalse((Path(tmp) / "locks" / "gpu.lock").exists())
                base = rl.baseline_run(rl.load_task(p))
                self.assertEqual(base["scores"], [1.0] * 6)
                self.assertFalse((Path(tmp) / "locks" / "gpu.lock").exists())

    def test_busy_and_stale_locks_stop_the_run_and_are_not_broken(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_task(tmp, LOCK_TASK)
            lockdir = Path(tmp) / "locks"
            lockdir.mkdir()
            import socket
            (lockdir / "gpu.lock").write_text(json.dumps({"holder": "other", "host": socket.gethostname(),
                                                          "pid": os.getpid(), "since": time.time()}))
            with mock.patch.dict(os.environ, {"REACTIVE_LOCK_DIR": str(lockdir)}):
                with self.assertRaises(SystemExit) as cm:
                    quiet(rl.Run(rl.load_task(p), rl.KeepBackend(), tmp).run)
                self.assertIn("held by other", str(cm.exception))
                (lockdir / "gpu.lock").write_text(json.dumps({"holder": "dead", "host": socket.gethostname(),
                                                              "pid": 2 ** 22 + 12345, "since": 0}))
                with self.assertRaises(SystemExit) as cm:
                    quiet(rl.Run(rl.load_task(p), rl.KeepBackend(), tmp).run)
                self.assertIn("stale", str(cm.exception))
                self.assertTrue((lockdir / "gpu.lock").exists())

    def test_lock_released_when_the_run_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_task(tmp, LOCK_TASK)
            with mock.patch.dict(os.environ, {"REACTIVE_LOCK_DIR": f"{tmp}/locks", "TEST_FAIL_AT": "3"}):
                with self.assertRaises(SystemExit):
                    quiet(rl.Run(rl.load_task(p), rl.KeepBackend(), tmp).run)
                self.assertFalse((Path(tmp) / "locks" / "gpu.lock").exists())

    def test_command_hooks_claim_renew_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_task(tmp, LOCK_TASK)
            tool, log = Path(tmp) / "locktool.py", Path(tmp) / "calls.log"
            tool.write_text(LOCK_TOOL)
            base = f"{sys.executable} {tool} {log}"
            env = {"REACTIVE_LOCK_ACQUIRE": f"{base} acquire {{name}} {{holder}}",
                   "REACTIVE_LOCK_RELEASE": f"{base} release {{name}} {{holder}}",
                   "REACTIVE_LOCK_RENEW": f"{base} renew {{name}} {{holder}}", "REACTIVE_LOCK_RENEW_S": "0"}
            with mock.patch.dict(os.environ, env):
                quiet(rl.Run(rl.load_task(p), rl.KeepBackend(), tmp).run)
                calls = [c.split()[0] for c in log.read_text().splitlines()]
                self.assertEqual(calls[0], "acquire")
                self.assertEqual(calls[-1], "release")
                self.assertEqual(calls.count("renew"), 6)
                self.assertTrue(all(c.split()[1] == "gpu" for c in log.read_text().splitlines()))
                Path(f"{log}.acquire.fail").write_text("")
                with self.assertRaises(SystemExit) as cm:
                    quiet(rl.Run(rl.load_task(p), rl.KeepBackend(), tmp).run)
                self.assertIn("not claimed", str(cm.exception))
                Path(f"{log}.acquire.fail").unlink()
                Path(f"{log}.renew.fail").write_text("")
                with self.assertRaises(SystemExit) as cm:
                    quiet(rl.Run(rl.load_task(p), rl.KeepBackend(), tmp).run)
                self.assertIn("lost lock", str(cm.exception))
                self.assertEqual(log.read_text().splitlines()[-1].split()[0], "release")


class LockEdges(unittest.TestCase):
    def test_bad_template_is_reported_and_release_continues(self):
        import reactive_locks
        with tempfile.TemporaryDirectory() as tmp:
            env = {"REACTIVE_LOCK_ACQUIRE": f"{sys.executable} -c pass", "REACTIVE_LOCK_RELEASE": "tool {oops}"}
            with mock.patch.dict(os.environ, env):
                locks = reactive_locks.Locks(["a", "b"], "t")
                locks.acquire()
                self.assertEqual(locks.held, ["a", "b"])
                with redirect_stderr(io.StringIO()) as err:
                    locks.release()
                self.assertEqual(locks.held, [])
                self.assertEqual(err.getvalue().count("release it by hand"), 2)
            with mock.patch.dict(os.environ, {"REACTIVE_LOCK_ACQUIRE": "tool {oops}", "REACTIVE_LOCK_RELEASE": "x"}):
                with self.assertRaises(SystemExit) as cm:
                    reactive_locks.Locks(["a"], "t").acquire()
                self.assertIn("bad lock command template", str(cm.exception))


class ClaudeMock(unittest.TestCase):
    def test_resume_cost_cap_and_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "calls.jsonl"
            mock_cli = Path(tmp) / "claude"
            mock_cli.write_text(textwrap.dedent(f'''\
                #!{sys.executable}
                import json, sys, pathlib
                args = sys.argv[1:]
                with open({str(log)!r}, "a") as f:
                    f.write(json.dumps(args) + "\\n")
                pathlib.Path("policy.py").write_text({TRACKING_POLICY!r})
                print(json.dumps({{"result": "Observed: x. Changed: tracking. Prediction: better.",
                                   "session_id": "sess-1", "total_cost_usd": 0.5, "is_error": False}}))
                '''))
            mock_cli.chmod(0o755)
            run = rl.Run(rl.load_task(TOY), rl.ClaudeBackend(binary=str(mock_cli)), tmp, decisions=6, max_cost=0.9)
            res, _ = quiet(run.run)
            calls = [json.loads(x) for x in log.read_text().splitlines()]
            self.assertEqual(len(calls), 2)
            self.assertNotIn("--resume", calls[0])
            self.assertIn("--resume", calls[1])
            self.assertIn("Read,Edit,Write,Glob,Grep", calls[0])
            self.assertIn("--restricted", calls[0])
            self.assertNotIn("--add-dir", calls[0])
            self.assertFalse((run.dir / "reference" / "task_source.py").exists())
            self.assertEqual(res["cost_usd"], 1.0)
            self.assertTrue(any(e["type"] == "budget_reached" for e in rl.read_events(run.dir)))
            self.assertIn("installed v001", rl.show_lines(run.dir)[0])


class Cli(unittest.TestCase):
    def test_say_compare_estimate(self):
        with tempfile.TemporaryDirectory() as tmp:
            quiet(rl.main, ["run", str(TOY), "--run-dir", tmp, "--steps", "20"])
            quiet(rl.main, ["run", str(TOY), "--run-dir", tmp, "--steps", "20", "--seed", "1"])
            runs = sorted(Path(tmp).iterdir())
            self.assertEqual(len(runs), 2)
            _, out = quiet(rl.main, ["compare", str(runs[0]), str(runs[1])])
            self.assertIn("held_out_policy", out)
            quiet(rl.main, ["say", str(runs[0]), "hello"])
            self.assertEqual((runs[0] / "notes.txt").read_text(), "hello\n")
            _, out = quiet(rl.main, ["estimate", "--total-steps", "100", "--sec-per-step", "2"])
            self.assertIn("decisions that keep waiting", out)


if __name__ == "__main__":
    unittest.main()
