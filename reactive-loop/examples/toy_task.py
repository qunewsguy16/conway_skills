"""Toy task for reactive_loop: track a target that moves halfway through the run.

Deterministic per step, so `reactive_loop.py check examples/toy_task.py` must print OK. A fixed setting cannot be
right in both halves; a policy that reacts to the score and the error sign can. Use it to learn the protocol.
"""
import random

GOAL = "Toy drift task: keep x near a hidden target that moves; judged by the mean score over all 60 steps"
FACTS = "The target is constant for long stretches and may move. Each step costs nothing."
TOTAL_STEPS = 60
HOLDOUT_STEPS = 20  # steps 61 to 80: the final programs run there with no decisions, unseen by the agent
KNOBS = {
    "x": {"type": "float", "min": -10.0, "max": 10.0},
    "mode": {"type": "str", "choices": ["plain", "damped"]},
}
BASELINE = {"x": 0.0, "mode": "plain"}
TRIAL = 3
REDO_SAFE = True


def target(step):
    return 3.0 if step <= 30 else -2.0


def run_step(step, params):
    noise = random.Random(step).gauss(0.0, 0.1)
    err = params["x"] - target(step)
    if params["mode"] == "damped":
        err *= 0.9
    return {"score": -err * err + noise, "error_sign": 1 if err > 0 else -1}


def validate(params):
    """Held-out check of fixed settings: the same process on steps the run never saw (61 to 80)."""
    scores = [run_step(s, params)["score"] for s in range(61, 81)]
    return {"held_out_mean": sum(scores) / len(scores)}
