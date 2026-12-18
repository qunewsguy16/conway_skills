---
name: reactive-loop
description: Attach an OPAL-style reactive loop to a long run, batch or pipeline. An agent reads signals and rewrites a small policy mid-run, with a keep-mode check, trial and revert, a blind held-out judge and caps. Literal OPAL for PyTorch torch.optim training; a tested stdlib harness (scripts/reactive_loop.py) for any other loop that applies settings and gets a score back. Use for OPAL, reactive optimizer, make this react, attach a loop.
auto-activate: true
---

# Reactive loop (the OPAL pattern)

## Source

Reactive Optimizers / OPAL ("OPtimizer with an Agent in the Loop"). Xingjian Bai, Jia-Hao Liang, Jayden Teoh and Vincent Sitzmann, October 2026.
- Paper: arXiv:2610.33826.
- Code: github.com/xingjian-bai/opal (MIT; `pip install opal-optimizer`; v0.3.10 on 2026-10-30).

Not Google Opal or Optimizely Opal. Check OPAL's CHANGELOG before you rely on a version detail.

## The idea

A normal run follows a recipe fixed before it starts. A reactive loop puts an agent inside the run. At set points the agent reads what the run reports and rewrites the small program that decides what happens next. It does not always help: in OPAL's own runs most beat the official recipe, and one ended worse.

## The nine parts

A loop goes live only when all nine exist. If one is missing, the verdict is "attach later": name the missing part.

1. **Goal sentence.** What the run makes, and how it is judged at the end. Ask the owner; never invent the metric.
2. **Policy file** (OPAL: `updater.py`). The one small program the agent may rewrite, with a do-not-touch list beside it.
   - A policy maps the run's history to settings, so it needs no file, network or process access.
   - The harness lets it import only a short list of modules and rejects the rest. That is a check, not a sandbox.
3. **Probe file** (OPAL: `analysis.py`). The agent writes its own summaries of the signals. Probes only read. A probe may wake the agent early.
4. **Decision points.** A fixed budget. A fifth of them fall in the first 5% of the run and the rest are spread evenly. Wakes, non-finite scores and rollbacks add decisions, up to about 2x the scheduled count. "Keep everything" is always a valid decision.
5. **Keep mode first.** Wrap the run with a policy that changes nothing. The output must match the plain run step for step before anything costs money. Harness: `reactive_loop.py check task.py`.
6. **Trial and revert.** A new policy runs on trial. If it fails, the last good version and its state come back, and every version is kept.
   - The harness also reverts on an invalid proposal or a `GUARD` breach, and reruns the failed step when the task sets `REDO_SAFE`.
   - Reverting does not undo damage already done, so a bad step must be cheap.
7. **Ledger.** One record for the whole run. Each decision says what it saw, what it changed and what it predicts. The next decision checks the last prediction.
8. **Blind judge.** The agent never sees the final judging metric or the test data.
   - **Judge the policy, not its last settings.** Run the final policy over held-out steps with no decisions; in the harness, `HOLDOUT_STEPS` gives `held_out_policy`. The last settings held fixed (`final_validation`) are a weaker claim, and the candidate for a new static default.
   - **No lookahead.** During the run the agent must not read the run's records (`events.jsonl`, `heldout.jsonl`, `result.json`) or the data files. A model may also remember historical data, such as prices or past weather, so judge on data from after its training cutoff.
   - OPAL shows the agent the values passed to `opt.report_validation`, a split it may tune on. The harness hides held-out results unless `--show-validation` is passed.
9. **Caps.** A cost cap (OPAL `max_cost_usd`; harness `--max-cost-usd` for the claude backend), a decision cap and a waiting cap. A decision takes about 40 s, so short runs drown in waiting; `estimate` shows the multiple.

## Fit test

Answer yes or no:
1. Does it run long, or repeat many times?
2. Is there a signal you can read while it runs?
3. Is there a small policy that can change mid-run without a restart?
4. Is the end judgment separate from that signal?
5. Is a bad decision cheap or reversible?

All yes: attach. Any no: "attach later" (say which) or "no". Never attach to live trading, sending, publishing, or writes to someone's library or database.

## Steps

1. Run the fit test and give the result in one line.
2. Pick the path:
   - **Literal OPAL** for `torch.optim` training: follow OPAL's own `skills/train-with-agent/SKILL.md`, never edit OPAL's files, and configure through `opal.wrap(...)`.
   - **The harness** for anything else: write `task.py` from `examples/toy_task.py` and read `references/generic-loop.md`.
3. Agree the goal sentence and the do-not-touch list with the owner.
4. Prove keep mode, with `backend="keep"` for OPAL or `reactive_loop.py check` for the harness.
5. Estimate waiting and cost, then ask for the cost cap.
6. Launch only after a yes. Set `LOCKS` in `task.py` so the run claims its GPU or disk lock first and releases it on any exit.
7. After the run, read `show`, `report.md` and `compare` against a `baseline` run. Judge on `held_out_policy`, then on `final_validation`, never on the run's own scores. Have a second model check before a winning policy becomes a default.

## Running the harness

```bash
H=<this skill>/scripts
python3 $H/reactive_loop.py check task.py                       # keep mode must match the plain run
python3 $H/reactive_loop.py estimate --total-steps N --sec-per-step S --decisions K
python3 $H/reactive_loop.py baseline task.py --out reactive_runs/base.json
python3 $H/reactive_loop.py run task.py --backend mailbox --decisions K    # Claude in this session answers
python3 $H/reactive_loop.py run task.py --backend claude --max-cost-usd 5 --model claude-sonnet-5-5
python3 $H/reactive_loop.py show reactive_runs/<run>
python3 $H/reactive_loop.py compare reactive_runs/base.json reactive_runs/<run>
```

**Mailbox mode.** Start the run in the background. Wait for each `mailbox/request-NNN.md` with a monitor, not fixed sleeps, then for each one:
1. Check the last prediction against the numbers.
2. Edit `workspace/policy.py` and `workspace/analysis.py`, or keep them.
3. Write the rationale JSON (`observed`, `changed`, `prediction`, `rules`) to a `.tmp` file, then move it to `mailbox/response-NNN.json`.

Read only the request, the workspace, and `reference/` when it is shared.

## Files

- `scripts/reactive_loop.py`: the harness. Commands: run, baseline, check, estimate, show, say, compare.
- `scripts/reactive_locks.py`: named locks with command hooks for your own lock tool, or atomic lock files.
- `scripts/reactive_report.py`: estimates, summaries and reports.
- `scripts/protocol.md`: the agent's instructions; pass `--prompt` to use your own.
- `scripts/test_reactive_loop.py`: 27 tests, with no agent and no cost. Run them with `python3 -m unittest discover -s scripts`.
- `examples/toy_task.py`: a target that moves halfway through the run. Learn the protocol on it.
- `references/generic-loop.md`: the harness contract in full.
- `references/attach-map.md`: where this attaches in the qunewsguy16 repositories, with file:line references.
