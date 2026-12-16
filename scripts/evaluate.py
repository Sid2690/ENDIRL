"""Score policies in-distribution and out-of-distribution.

The agent trains on baseline through +-30 % mean rainfall. Every suite below is
scored in turn: seen years, held-out years of the same scenarios, then two
shifts training never saw - +-40 % mean, and the warming runs where intensity is
redistributed at constant mean.

  uv run python scripts/evaluate.py --model runs/sac_seed0_2M/best_model
  uv run python scripts/evaluate.py --suite in-dist      # one suite only
  uv run python scripts/evaluate.py                      # baselines only
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from damrl.baselines import BASELINES
from damrl.config import OUT_DIR, load_config
from damrl.dam_env import DamEnv
from damrl.scenarios import (
    EVAL_SCENARIOS,
    OOD_MEAN_SCENARIOS,
    OOD_WARMING_SCENARIOS,
    TRAIN_SCENARIOS,
)

TERMS = ("supply", "demand", "danger", "flood", "catastrophic")
SUITES = {
    "train": ("train (seen years)", TRAIN_SCENARIOS, "train"),
    "in-dist": ("in-dist (held out)", EVAL_SCENARIOS, "test"),
    "ood-mean": ("OOD mean +-40%", OOD_MEAN_SCENARIOS, "all"),
    "ood-warming": ("OOD warming", OOD_WARMING_SCENARIOS, "all"),
}


def rollout(policy, env, episodes: int, seed: int = 0, normaliser=None) -> dict:
    """Run a policy for several episodes and average the outcome.

    Args:
        policy: callable taking (obs, env) and returning an action.
        env: the DamEnv to run in.
        episodes: number of episodes to average over.
        seed: base seed; episode i uses seed + i.
        normaliser: VecNormalize whose statistics scale the observation before
            it reaches the policy; None to pass the raw observation.

    Returns:
        Mean return, failure rate, level and flow statistics, and each reward
        term summed over the episode.
    """
    rows = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        totals = dict.fromkeys(TERMS, 0.0)
        ret = spill = 0.0
        levels, floods, weeks = [], [], []
        failed = False
        for _ in range(env.episode_steps):
            scaled = obs if normaliser is None else normaliser.normalize_obs(
                obs.reshape(1, -1))
            obs, r, term, trunc, info = env.step(policy(scaled, env))
            ret += r
            for k in TERMS:
                totals[k] += info[k]
            spill += info["spill_mcm"]
            levels.append(info["level_m"])
            floods.append(info["flooded_ha"])
            if info["week_settled"]:
                weeks.append(info["week_released_mcm"])
            failed |= term
            if term or trunc:
                break
        rows.append({
            "return": ret, "failed": float(failed), "spill_mcm": spill,
            "peak_level_m": max(levels), "min_level_m": min(levels),
            "peak_flood_ha": max(floods),
            "week_mcm": float(np.mean(weeks)) if weeks else 0.0,
            **totals,
        })
    return pd.DataFrame(rows).mean().to_dict()


def load_agent(model_path: str, cfg):
    """Load a saved SB3 model and its observation normaliser.

    Args:
        model_path: path to the saved model, with or without .zip.
        cfg: loaded Config, used to build the env the normaliser wraps.

    Returns:
        Tuple of a policy callable and the VecNormalize, or (None, None) when
        no path was given.
    """
    if not model_path:
        return None, None
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    path = Path(model_path)
    algo = SAC if "sac" in str(path).lower() else PPO
    model = algo.load(path)

    vec = path.parent / "vecnormalize.pkl"
    normaliser = None
    if vec.exists():
        normaliser = VecNormalize.load(str(vec), DummyVecEnv([lambda: DamEnv(cfg)]))
        normaliser.training = False
        normaliser.norm_reward = False
    else:
        print(f"note: {vec} not found - scoring on unnormalised observations")

    return lambda obs, env: model.predict(obs, deterministic=True)[0], normaliser


def main():
    """Score the baselines, and a saved model when one is given."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None, help="path to a saved SB3 model")
    ap.add_argument("--suite", choices=list(SUITES), default=None,
                    help="score one suite instead of all four")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    cfg = load_config()
    agent, normaliser = load_agent(args.model, cfg)
    suites = [SUITES[args.suite]] if args.suite else list(SUITES.values())

    rows = []
    for label, scenarios, split in suites:
        env = DamEnv(cfg, scenarios=scenarios, split=split, seed=args.seed)
        policies = [(name, cls(), None) for name, cls in BASELINES.items()]
        if agent is not None:
            policies.insert(0, ("agent", agent, normaliser))
        for name, policy, norm in policies:
            stats = rollout(policy, env, args.episodes, args.seed, norm)
            rows.append({"suite": label, "policy": name,
                         "years": len(env.library), **stats})

    df = pd.DataFrame(rows)
    cols = ["suite", "policy", "years", "return", "failed", "peak_level_m",
            "min_level_m", "week_mcm", "peak_flood_ha", "spill_mcm"]
    print("\n" + df[cols].round(2).to_string(index=False))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "evaluation.csv", index=False)
    print(f"\nwritten -> {OUT_DIR / 'evaluation.csv'}")

    if agent is not None and not args.suite:
        seen = df[df["policy"] == "agent"].set_index("suite")["return"]
        base = seen.get("in-dist (held out)")
        if base:
            print("\ngeneralisation gap, against held-out in-distribution:")
            for label in ("OOD mean +-40%", "OOD warming"):
                if label in seen:
                    print(f"  {label:>18}: {100 * (seen[label] / base - 1):+6.1f} %")

    if float(df["flood"].abs().max()) < 1e-6:
        print("\nNOTE: the flood term is identically zero for every policy - it is "
              "contributing no gradient. Check that releases push the cumulative "
              "downstream volume into the rising part of data/g_of_V.csv.")


if __name__ == "__main__":
    main()
