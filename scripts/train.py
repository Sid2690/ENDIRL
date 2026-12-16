"""Train a reservoir-operation policy with Stable-Baselines3.

  uv run python scripts/train.py
  uv run python scripts/train.py --algo ppo --timesteps 200000
"""

import argparse
from pathlib import Path

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CallbackList, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from damrl.config import REPO_ROOT, load_config
from damrl.dam_env import DamEnv
from damrl.scenarios import EVAL_SCENARIOS
from damrl.tb_logging import ReservoirLogger

ALGOS = {"sac": SAC, "ppo": PPO}


def main():
    """Train an agent and save it under outputs/."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    cfg_path = pre.parse_known_args()[0].config
    cfg = load_config(cfg_path) if cfg_path else load_config()
    ap = argparse.ArgumentParser(description=__doc__, parents=[pre])
    ap.add_argument("--algo", choices=list(ALGOS), default=cfg.train["algo"])
    ap.add_argument("--timesteps", type=int, default=cfg.train["total_timesteps"])
    ap.add_argument("--seed", type=int, default=cfg.train["seed"])
    ap.add_argument("--n-envs", type=int, default=cfg.train["n_envs"])
    ap.add_argument("--observed-only", action="store_true",
                    help="train on the 6 observed years instead of synthetic ones")
    ap.add_argument("--gamma", type=float, default=cfg.train.get("gamma", 0.99))
    ap.add_argument("--log-freq", type=int, default=1000)
    ap.add_argument("--progress", action="store_true",
                    help="show a progress bar instead of periodic tables")
    ap.add_argument("--subproc", action="store_true",
                    help="run parallel envs in separate processes")
    ap.add_argument("--gradient-steps", type=int, default=1,
                    help="SAC gradient updates per collection round")
    ap.add_argument("--learning-starts", type=int, default=10000,
                    help="steps collected before the first gradient update")
    ap.add_argument("--eval-every", type=int, default=100000,
                    help="total timesteps between held-out evaluations")
    ap.add_argument("--out", default=str(REPO_ROOT / "runs"))
    args = ap.parse_args()

    steps = (f"{args.timesteps // 1_000_000}M" if args.timesteps >= 1_000_000
             else f"{args.timesteps // 1000}k")
    out = Path(args.out) / f"{args.algo}_seed{args.seed}_{steps}"
    out.mkdir(parents=True, exist_ok=True)

    kw = {"cfg": cfg, "synthetic": not args.observed_only, "split": "train"}
    n_envs = args.n_envs
    vec_cls = SubprocVecEnv if (n_envs > 1 and args.subproc) else None
    venv = make_vec_env(DamEnv, n_envs=n_envs, seed=args.seed, env_kwargs=kw,
                        vec_env_cls=vec_cls)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # evaluate on held-out years, so the callback measures generalisation
    eval_kw = {**kw, "split": "test", "scenarios": EVAL_SCENARIOS}
    eval_venv = make_vec_env(DamEnv, n_envs=1, seed=args.seed + 1000,
                             env_kwargs=eval_kw)
    eval_venv = VecNormalize(eval_venv, norm_obs=True, norm_reward=False,
                             training=False, clip_obs=10.0)

    extra = {}
    if args.algo == "sac":
        # one update per collection round, not per transition: with n_envs
        # parallel envs that is one update per n_envs steps
        extra = {"train_freq": (1, "step"),
                 "gradient_steps": args.gradient_steps,
                 "learning_starts": args.learning_starts}

    model = ALGOS[args.algo](
        "MlpPolicy", venv, verbose=0 if args.progress else 1, seed=args.seed,
        gamma=args.gamma, tensorboard_log=str(out / "tb"), **extra,
    )
    callbacks = CallbackList([
        ReservoirLogger(log_freq=args.log_freq),
        EvalCallback(eval_venv, best_model_save_path=str(out),
                     log_path=str(out),
                     # eval_freq counts calls per env, so divide by n_envs to
                     # get the intended spacing in total timesteps
                     eval_freq=max(args.eval_every // n_envs, 1),
                     n_eval_episodes=5, deterministic=True),
    ])
    model.learn(total_timesteps=args.timesteps, callback=callbacks,
                progress_bar=args.progress)
    model.save(out / "final_model")
    venv.save(str(out / "vecnormalize.pkl"))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
