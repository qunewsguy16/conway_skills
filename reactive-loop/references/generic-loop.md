# The harness: scripts/reactive_loop.py

This file applies OPAL's contract to any loop that applies settings and gets a score back. A step is whatever the process repeats: one probe encode, one source file, one backtest window, one eval batch. It is stdlib only and needs Python 3.10 or newer.

## The task adapter (task.py, yours, fixed for the agent)

```python
GOAL = "what runs; what judges it at the end"   # from the user, never invented
TOTAL_STEPS = 40
KNOBS = {"crf_offset": {"type": "float", "min": -8, "max": 8},
         "preset": {"type": "int", "min": 2, "max": 8},
         "tune": {"type": "str", "choices": ["ssim", "psnr"]}}
BASELINE = {"crf_offset": 0.0, "preset": 4, "tune": "ssim"}   # what the process does today

def run_step(step, params):            # run one step with these settings; small JSON back
    return {"score": 0.0, "size_mb": 0.0}

# optional
SCORE_KEY = "score"; HIGHER_IS_BETTER = True
TRIAL = 3                              # steps a new policy is on trial
REDO_SAFE = False                      # True if a failed step can be run again with the previous policy
FACTS = "free text the agent sees"
EXTRA_IMPORTS = ()                     # more modules the agent's programs may import
def GUARD(obs, params): ...            # return a reason to put a policy on trial back, or None
HOLDOUT_STEPS = 10                     # run_step also serves steps TOTAL_STEPS+1 .. +10 on held-out data
def validate(params): ...              # held-out score of fixed settings; hidden from the agent by default
LOCKS = ["gpu"]                        # named locks claimed before step 1, released on any exit
```

Rules for the adapter:

- **Fail loudly.** `run_step` raises when the step cannot run. A failure under the baseline settings stops the run, because it means the adapter is broken.
- **One step depends only on its inputs.** Steps take `(step, params)` and nothing else: no hidden counters, no clock in the score, no caches that change results. `check` catches violations.
- **Keep the knob surface small.** It holds the settings a person would tune between runs. It never holds targets, budgets, data paths or anything outside the process.
- **Hold out real data.** Held-out steps and `validate` must read data no run step ever reads: a later time span, other files, other titles.
  - `HOLDOUT_STEPS`: after the run, the final programs continue over those steps with no decisions. This gives `held_out_policy`, the verdict for an adaptive policy. `baseline` and `check` run the same steps with the baseline settings.
  - `validate(params)`: scores the last settings held fixed. This gives `final_validation`, the candidate for a new static default. With `--validation-every N`, it also runs at unannounced steps during the run. Results go to `heldout.jsonl` and are hidden from the agent unless you pass `--show-validation`.

## What the agent edits

- `workspace/policy.py` defines `propose(step, history, state)` and returns knob values.
  - `history` lists every past step: step, version, params, score, obs, error.
  - `state` persists across calls.
  - A missing knob takes its baseline value. A value out of range is an error; it is never clamped.
- `workspace/analysis.py` defines `analyze(history, memory)` and returns `{"report": ...}` and/or `{"wake": "..."}`. It can set `EVERY`.
- Imports are allowlisted: math, statistics, random, json, collections, itertools, functools, bisect, heapq, copy, fractions, decimal.
- A static scan rejects:
  - `open`, `exec`, `eval`, `getattr`, `type` and `__import__`;
  - dotted, relative and star imports;
  - private or module-valued names in `from X import`;
  - any attribute starting with `_`, or with a frame, code or traceback prefix (`gi_`, `cr_`, `ag_`, `f_`, `tb_`, `co_`, `func_`);
  - any attribute through which an allowed module exposes another module (`statistics.sys`, `fractions.operator`, ...). That set is computed from the live modules.

  It is a check, not a sandbox: format strings can still read attributes, and a determined program may find another way out.

## How a swap behaves

- **Policy changed:** a new version takes over at the next step and runs on trial for `TRIAL` steps. During the trial, an exception in `propose`, an invalid proposal, a task failure or a `GUARD` breach restores the previous good version and its saved state. With `REDO_SAFE`, the failed step is then rerun. After the trial, an error still restores the previous version.
- **Only analysis changed:** the analysis reloads. The policy, its state and its trial carry on.
- **Rejected:** a file that fails the scan or the import is not installed. The agent sees why at the next decision. A program file the agent deletes is put back.
- **Kept:** every version goes to `programs/vNNN/`, and a rollback appears as a new version that restores an old one.
- **Rollback reported:** a rollback asks for a decision at the next step. If a decision already ran at that step, the agent sees the rollback at the following one.

## Schedule and budget

- `--decisions N` defaults to min(20, steps/5). Placement:
  - `--schedule front` (default): a fifth of the decisions over the first 5% of the run, the rest spread evenly over the remainder.
  - `uniform`: spaced evenly.
  - `5,20,40`: exactly these steps.
- No decision falls on step 1, because there is nothing to read yet.
- With `--every E`, decisions fall just after an analysis call, at step k·E+1, so each decision reads a fresh report.
- With `front` and one decision, it falls in the first 5% of the run, as in OPAL. `uniform` leaves one gap before the end, where OPAL snaps its last decision away.
- Wakes add decisions, up to `--max-wakes` (by default the scheduled count, so at most 2x in total).
- `--max-cost-usd` applies to the claude backend only. It stops asking once the agent's spend reaches the cap, and the run continues with the programs it has.
- `estimate --total-steps N --sec-per-step S [--decisions K] [--usd-per-decision X]` shows the waiting as a multiple of the run's own time, and how many decisions keep it within 4x. It assumes 40 s per decision.

## Backends

| Backend | Who decides | Use |
|---|---|---|
| keep | nobody | identity check, baseline-equivalent runs |
| mailbox | whoever answers `mailbox/request-NNN.md` with `response-NNN.json`, normally Claude in the session that started the run | interactive; no extra cost |
| claude | `claude -p --restricted` headless in `workspace/`. One resumed conversation; tools Read/Edit/Write/Glob/Grep, confined to the workspace (plus `reference/` with `--share-code`); accept-edits; no prompts; `--max-budget-usd` set to what is left of the cap. `--model` picks the model | unattended runs |

- The claude backend's flags were checked against Claude Code 2.1.319 and 2.1.352: `--output-format json`, `--restricted`, `--add-dir`, `--resume`, `--tools`, `--permission-mode acceptEdits`, `--permission-prompts none`, `--max-budget-usd`, `--model` and `--effort`.
- The tests run it against a mock CLI. One live run on 2026-12-18 (Claude Code 2.1.352, `examples/toy_task.py`, `--decisions 1 --max-cost-usd 1`) made two decisions, one an analysis wake. Both installed and passed their trials, for $0.78 in all, at about 87 s each. The final policy's held-out mean was -0.04, against -4.01 for the baseline. Repeat that one-decision run after a CLI update, and pass `--sec-per-decision 90` to `estimate`.
- It adds up `total_cost_usd` from every reply. If the CLI reports a running total instead, the cap stops the run early, never late.
- The adapter's source is shared only with `--share-code`, because it usually names the data files and the held-out split.

## Locks

`LOCKS = ["gpu"]` in the task makes `run`, `baseline` and `check` claim each named lock before the first step and release it on success, failure, Ctrl-C or SIGTERM. See `scripts/reactive_locks.py`.

- **With your lock tool:** set `REACTIVE_LOCK_ACQUIRE` and `REACTIVE_LOCK_RELEASE` to command templates with `{name}` and `{holder}`, and optionally `REACTIVE_LOCK_RENEW` plus `REACTIVE_LOCK_RENEW_S` (default 300).
  - Exit 0 means claimed; anything else stops the run before it starts.
  - Renew runs between steps. A failed renew stops the run, so another job is never run beside it.
  - Commands run without a shell.
- **Without one:** an atomic lock file per name in `REACTIVE_LOCK_DIR` (default `~/.reactive_locks`). A busy lock names its holder. A stale one (its process is gone) is reported, never broken.
- A hard kill or power loss leaves the lock held. A lease in your lock tool, or removing the stale file by hand, covers that. Make the lease longer than the longest single step.

## Run folder

```
reactive_runs/<time>-<pid>-<hex>/
  run.json  events.jsonl  heldout.jsonl  result.json  report.md  notes.txt
  workspace/  policy.py analysis.py PROTOCOL.md NOTES.md scratch/
  reference/task_source.py      (only with --share-code)
  programs/vNNN/                (every installed version)
  mailbox/request-NNN.md, response-NNN.json
```

## Differences from OPAL, on purpose

| OPAL | Here | Why |
|---|---|---|
| updater runs every step on the GPU | policy runs once per step on the host | steps are seconds to minutes, not milliseconds |
| programs can use torch and anything installed | allowlisted imports, static scan | a policy maps history to settings and needs nothing else |
| trial reverts on exceptions only | also on invalid proposals and an optional GUARD | an encode or backtest step is discrete, so a bad one is seen at once |
| first failing update undone from a snapshot | `REDO_SAFE` reruns the step | a step here is a pure function of its settings when the adapter says so |
| `eval_integrity` flags parameter moves | validation never calls the policy | the agent cannot see when validation runs, so it cannot game it |
| `validation=N` values are shown to the agent | held-out results hidden by default | here the held-out data is the verdict, not a split to tune on |
| the training script is shared by default | the adapter is shared only with `--share-code` | an adapter names its data and its held-out split |
