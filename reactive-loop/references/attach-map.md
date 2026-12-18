# Code attach points (qunewsguy16 repositories)

This map comes from a static read of the public repositories on 2026-11-08. The file:line references were checked twice by a second model, and only the Harvard adapter has been run. Re-read the cited lines before wiring anything, because code moves. Tiers:

- A: literal OPAL (a `torch.optim` training loop).
- B: the harness in `scripts/reactive_loop.py` (a repeated step with a numeric score).
- C: no fit today.

| Repository | Tier | Attach point | Score per step | Do not touch (at least) |
|---|---|---|---|---|
| faceswap | A | `lib/training/optimizer.py:208` builds a `torch.optim` optimizer (Keras 3 on the torch backend); step at `:371`; loop at `scripts/train.py:343` | training loss per iteration | training images and alignments, model, iterations, loss config, clipping mode |
| OpenJarvis | A + B | A: `learning/training/lora.py:215` AdamW, step `:412`; `orchestrator/sft_trainer.py:283`; `intelligence/orchestrator/grpo_trainer.py:161/169`, step `:330`; `intelligence/grpo_trainer.py:211`, step `:365`. B: `learning/optimize/optimizer.py:194` | A: loss. B: benchmark accuracy | eval datasets and scorers, base models, trace data, search-space `fixed` entries |
| ab-av1 | B | `src/command/crf_search.rs:256`; a step is one source through `ab-av1 crf-search` | predicted size % at the VMAF/XPSNR target | inputs, the target, VMAF model, encoder build |
| xav | B | `src/enc.rs:697` `tq_search_crf`, `:718` `tq_enc_loop`; a step is one source in target-quality mode | output size at the `--tq` target | sources, vship metric, target range, zones (no CRF in TQ mode, `src/chunk.rs:67`) |
| auto-boost-algorithm | B | `Auto-Boost-Essential/Auto-Boost-Essential.py:1063`, the zone formula; a step is one source through the four stages | final-pass metric per MB | sources, metric implementation, scene boundaries, the encoder build |
| Harvard-Algorithmic-Trading-with-AI | B | `backtest/reactive_bb_squeeze.py` (runs) | window return % | `implement/` (live orders), data, cash, commission, trading rules |
| moon-dev-ai-agents | B | walk-forward backtests over `src/data/BTC-USD-15m.csv`; the RBI optimize loop at `src/agents/rbi_agent_pp_multi.py:1474` | window return %, RBI return_pct | everything live (below) |

## faceswap (A)

Wiring sketch, not run:

1. In `Optimizer.__init__`, after `self._warmup` exists: `self._optimizer = opal.wrap(self._optimizer, model.model, scheduler=self._warmup, total_steps=<iterations / gradient_accumulation>, goal=GOAL, backend="keep")`.
2. In `backward(loss)`, keep `self._last_loss = loss.detach()`.
3. In `step()`, call `self._optimizer.step(loss=self._last_loss)`, or `self._scaler.step(self._optimizer, loss=self._last_loss)` under mixed precision.
4. faceswap's autoclip, value and norm clipping are not plain global norm, so they stay in the loop and are frozen.
5. Run the LR finder (`optimizer.py:474`, a temporary `ExponentialLR`) before wrapping, or turn it off.

Check with `opal doctor` that the Keras model passes as a `torch.nn.Module`. There is no held-out set in faceswap, so the goal sentence must say what judges the run.

## OpenJarvis (A + B)

- **A:** in `lora.py`, wrap with `clip_grad_norm=self.config.max_grad_norm`, delete the loop's `clip_grad_norm_` (`:409`), and call `optimizer.step(loss=loss)`.
  - These runs are probably minutes long, and a decision takes about 40 s. Use them only on runs of an hour or more, or with `blocking=False`.
  - The bitsandbytes 8-bit optimizer is untested with OPAL.
- **B:** `jarvis optimize` already proposes configs with an LLM, over a `SearchSpace`. The contract adds a held-out benchmark split, trial and rollback, a written prediction per trial, and a keep run.
  - Keep `task.py` outside `learning/optimize/`. That package's `types.py` shadows the standard library when its folder is on `sys.path`.

## ab-av1 (B)

Adapter sketch, not run (there was no encoder in the session):

```python
import re, subprocess, time
from pathlib import Path
SOURCES = sorted(Path("/path/to/library").glob("*.mkv"))
HELD_OUT = sorted(Path("/path/to/held_out").glob("*.mkv"))      # never a run step
TARGET = 95.0
GOAL = "ab-av1 crf-search over my library at VMAF 95; judged by mean predicted size % on the held-out set"
TOTAL_STEPS, HOLDOUT_STEPS = len(SOURCES), len(HELD_OUT)
KNOBS = {"min_crf": {"type": "float", "min": 5, "max": 40}, "max_crf": {"type": "float", "min": 20, "max": 63},
         "crf_increment": {"type": "float", "min": 0.1, "max": 2.0}, "samples": {"type": "int", "min": 2, "max": 12}}
BASELINE = {"min_crf": 10.0, "max_crf": 55.0, "crf_increment": 1.0, "samples": 4}   # what you use today
REDO_SAFE = True
LOCKS = ["gpu"]
LINE = re.compile(r"crf (\S+) (\S+) (\S+) predicted .* \((\d+)%\) taking")

def run_step(step, p):            # steps past TOTAL_STEPS are the held-out sources
    path = (SOURCES + HELD_OUT)[step - 1]
    cmd = ["ab-av1", "crf-search", "-i", str(path), "--cache", "false", "--min-vmaf", str(TARGET),
           "--min-crf", str(p["min_crf"]), "--max-crf", str(p["max_crf"]),
           "--crf-increment", str(p["crf_increment"]), "--samples", str(p["samples"])]
    t = time.time()
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    m = LINE.search(re.sub(r"\x1b\[[0-9;]*m", "", out))
    if not m:
        raise RuntimeError("no crf found in range")   # a policy-made failure: rolled back
    return {"score": -float(m[4]), "crf": float(m[1]), "metric": float(m[3]), "seconds": round(time.time() - t, 1)}
```

The regex follows `print_result` at `crf_search.rs:411`. `--cache` takes a value (`crf_search.rs:84-89`, default true); it must be off for a step to depend only on its settings. Whether `--preset` is a knob is a taste call, because it trades encode time for size.

## xav (B)

- **Knobs:** existing CLI flags only:
  - `-f`/`--qp` search range (`src/main.rs:373`, stored as `qp_range`);
  - `--alt-param` (probe-only parameters);
  - `-m`, the metric aggregation mode (`aggregate_scores`, `src/tq.rs:219`).
- **Score:** output bytes per source second at the fixed `--tq` target.
- **Build:** needs the `vship` feature; `cargo test` covers `src/tests.rs`.
- **Cost:** each step is a full chunked encode with GPU metric passes, minutes per source.

## auto-boost-algorithm (B)

- **Shape A, no code change:** knobs are `--quality`, `--aggressive`, `--unshackle`, `--fast-speed`, `--final-speed` and optionally `--final-params`.
- **Shape B, needs a small refactor:** `calculate_zones` takes `multiplier`, `limit` and the percentile as arguments. The adapter caches stages 1 and 2 per source, writes zones with the policy's values, and runs stage 4.
- There are no tests or CI, so `reactive_loop.py check` on two or three short sources is the only safety net.

## Harvard-Algorithmic-Trading-with-AI (B, runs)

`backtest/reactive_bb_squeeze.py` loads `BBSqueezeADX` from `bb_squeeze_adx.py` on its own; that file is unchanged and its optimize grid does not run. It walks BTC 6h bars forward in 60-day windows, with 30 days of warmup and no trades during warmup. Measured on 2026-12-18 with backtesting 0.6.6 and TA-Lib 0.8.3:

- 42 run windows (2015-07 to 2022-07). `check` printed OK. The baseline (class defaults) averaged a -0.03% window return.
- 10 held-out windows (2022-08 to 2024-05) averaged -0.53%.
- Held fixed over the whole held-out span, the baseline returned -6.33% with max drawdown -16.7% over 45 trades. Buy and hold returned +195.5%.
- There is no overlap: run data ends 2022-07-13 18:00, and the held-out warmup starts 2022-07-14 12:00.
- The model behind the agent may remember BTC prices from 2015 to 2024. The honest test is data from after 2024-05-19: fresh bars, or paper trading.

## moon-dev-ai-agents (B, backtests only)

Never attach to these:
- `src/main.py`, and the trading, risk, copybot and sniper agents;
- `src/nice_funcs.py`, `nice_funcs_hyperliquid.py`, `nice_funcs_aster.py` and `nice_funcs_extended.py`, which all define `market_buy`/`market_sell`;
- the `src/config.py` risk limits;
- the publishing agents (tweet, tiktok, clips);
- `.env`.

Copy the Harvard adapter's pattern for walk-forward windows over `src/data/*.csv`, inside `conda activate tflow`, with backtesting.py and talib or pandas_ta. The RBI loop (`rbi_agent_pp_multi.py:1474`) is greedy on in-sample `return_pct`. The contract would add a held-out time split, versions with rollback, predictions, and a keep pass. Changing it changes that agent's behavior, so that is the owner's call.

## Not attached, and what would make each fit

| Repository | Why not | What would make it fit |
|---|---|---|
| edgequake | the only scored loop is `scripts/eval_micro.py` (word-F1 of PDF extraction); the knobs are Rust heuristics, not runtime settings | expose extraction thresholds as runtime config; then a step is one gold PDF |
| ai-job-search | ranking weights against recorded outcomes: few, and they arrive over weeks | about 50 recorded outcomes; then an offline replay of `seen_jobs.json` |
| SVT-AV1-Essential, svt-av1-hdr | the encoder under test; no outer loop | stay the frozen binary that ab-av1, xav and auto-boost drive |
| SoniTranslate, phaselimiter-gui | linear pipelines, no quality metric | a per-segment metric (loudness via ffmpeg ebur128, dubbing-sync error) |
| edit-mind | search weights (`packages/search/src/services/hybridSearch.ts:34`), no labelled relevance set | a small labelled query set |
| eclaire | the agent tool loop has no score and serves personal data | an offline eval set with a scorer |
| marketing-team | no eval suite; outputs publish | an offline draft-quality eval that never sends |
| Kometa | a scheduled sync with no score that writes to a media library | none sensible |
| Engram | a single forward-pass demo | a training script with `torch.optim` would make it tier A |
| marvin-template, conway_skills, 21-day-self-interview | documents and skills, no process loop | none |
| Carto, cities-skylines-2-mod-template, CS2-VuioCommons, RoadBuilder-CSII | game mods with empty or event-driven `OnUpdate` | none today |
| github-stars-viewer | a static viewer | none |
