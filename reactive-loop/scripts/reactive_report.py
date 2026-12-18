"""Read-side helpers for reactive_loop: estimates before a run, and summaries, decision lines and reports after."""
import json
import math
from pathlib import Path


def estimate(total, sec_per_step, decisions, sec_per_decision=40.0, usd_per_decision=None, cap=4.0):
    run = total * sec_per_step
    max_dec = max(1, int(cap * run // sec_per_decision))
    lines = [f"run without agent: {run / 3600:.2f} h ({total} steps x {sec_per_step:g} s)",
             f"decisions: {decisions}; waiting for the agent: {decisions * sec_per_decision / 3600:.2f} h "
             f"({decisions * sec_per_decision / max(run, 1e-9):.2f}x the run's own time; "
             f"{sec_per_decision:g} s per decision assumed, OPAL measured about 40 s)",
             f"decisions that keep waiting within {cap:g}x the run: {max_dec}"]
    if usd_per_decision is not None:
        lines.append(f"expected agent cost: ${decisions * usd_per_decision:.2f} (${usd_per_decision:g} per decision)")
    else:
        lines.append("expected agent cost: unknown; pass --usd-per-decision, or cap it with --max-cost-usd")
    return lines


def summarize(scores, higher=True):
    s = [x for x in scores if x is not None and math.isfinite(x)]
    if not s:
        return {}
    q = s[-max(1, len(s) // 4):]
    return {"n": len(s), "mean": sum(s) / len(s), "last_quarter_mean": sum(q) / len(q),
            "best": max(s) if higher else min(s)}


def read_events(run_dir):
    p = Path(run_dir) / "events.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def first_line(rat):
    if not isinstance(rat, dict):
        return str(rat)[:120]
    s = rat.get("changed") or rat.get("text") or rat.get("error") or rat.get("kept") or ""
    return " ".join(str(s).split())[:140]


def show_lines(run_dir):
    out = []
    for e in read_events(run_dir):
        if e["type"] == "decision":
            out.append(f"d{e['n']:03d} step {e['step']:>5} [{e['reason']}] {e['status']}: {first_line(e['rationale'])}")
        elif e["type"] in ("rollback", "rejected", "budget_reached", "trial_passed"):
            out.append(f"     step {e['step']:>5} {e['type']}: "
                       + json.dumps({k: v for k, v in e.items() if k not in ("t", "type", "step")})[:160])
    return out


def report_md(run_dir):
    run_dir = Path(run_dir)
    res = json.loads((run_dir / "result.json").read_text())
    lines = [f"# Reactive run {run_dir.name}", "", f"Goal: {res['goal']}", "",
             f"Backend {res['backend']}, {res['total_steps']} steps, {res['decisions']} decisions, "
             f"{res['wakes']} wakes, agent cost ${res['cost_usd']:.2f}.", "",
             "Summary: " + json.dumps(res["summary"]), ""]
    if "held_out_policy" in res:
        lines += [f"Held-out steps, final programs, no decisions: {json.dumps(res['held_out_policy']['summary'])}", ""]
    if res.get("final_validation") is not None:
        lines += [f"Held-out validation of the last settings, held fixed: {json.dumps(res['final_validation'])}", ""]
    lines += ["## Decisions and swaps", "", "```"] + show_lines(run_dir) + ["```", "",
              "## Versions", "", "| version | from step | fate |", "|---|---|---|"]
    lines += [f"| v{v['v']:03d} | {v['step']} | {v['fate']} |" for v in res["versions"]]
    lines += ["", f"Final settings: `{json.dumps(res['final_params'])}`", "",
              "Programs are in programs/; every request and response is in mailbox/ or events.jsonl."]
    return "\n".join(lines) + "\n"


def load_result(path):
    p = Path(path)
    return json.loads((p / "result.json" if p.is_dir() else p).read_text())
