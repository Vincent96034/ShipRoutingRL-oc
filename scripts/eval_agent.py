import os
import pathlib
import pickle
import datetime

import numpy as np
import pandas as pd
import stable_baselines3 as sb3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from core.config import get_config
from core.env_config import EnvConfig
from core.env.environment import ShipRouteEnv, ShipRouteWeatherFcstEnv
from core.services import (
    CopernicusWeatherQuerier,
    GlobalLandMaskChecker,
    XGBoostFuelModel,
)
from core.env.rendering import renderer_factory

VOYAGE_START_TIMES = [
    "2023-10-12 05:21:00",
    "2023-10-19 06:08:00",
    "2023-10-26 05:16:00",
    "2023-11-02 06:44:00",
    "2023-11-09 05:58:00",
    "2023-11-16 06:32:00",
    "2023-11-23 05:10:00",
]

ENV_MAP = dict(base=ShipRouteEnv, base_wx=ShipRouteWeatherFcstEnv)


def _iso_to_float(ts: str) -> float:
    """ISO-8601 string → np.datetime64[s] → float seconds since epoch."""
    return np.datetime64(ts, "s").astype(float)


def extract_stats(ep):
    rc = ep.reward_components_total
    # Round start_time to the nearest second (not milliseconds)
    start_time_sec = datetime.datetime.fromtimestamp(int(ep.start_time))
    return {
        "start_time": start_time_sec,
        "step_count": ep.step_count,
        "distance_total": ep.distance_total,
        "time_total": ep.time_total,
        "fuel_total": ep.fuel_total,
        "reward_total": ep.reward_total,
        "reward_fuel_component": float(rc.fuel),
        "reward_time_component": rc.time,
        "reward_step_component": rc.step,
        "reward_overdue_component": rc.overdue,
        "reward_destination_component": rc.destination,
        "reward_collision_component": rc.collision,
        "avg_speed": ep.speed_sum / ep.step_count if ep.step_count > 0 else 0,
    }


def sail_route(start_time, rl_agent, env, norm_wrapper, seed=42):
    options = {}
    if start_time is not None:
        options["start_time"] = start_time
    _obs, _ = env.reset(seed=seed, options=options)

    if norm_wrapper is not None:
        _obs = norm_wrapper.normalize_obs(_obs)

    cumulative_reward = 0
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action, _ = rl_agent.predict(_obs, deterministic=True)
        next_obs_raw, reward, terminated, truncated, _ = env.step(action)
        cumulative_reward += reward
        if norm_wrapper is not None:
            _obs = norm_wrapper.normalize_obs(next_obs_raw)
        else:
            _obs = next_obs_raw
        if terminated or truncated:
            break

    return cumulative_reward


def main(args):
    model_dir = pathlib.Path(args.model_dir)
    model_file = args.model_file
    vecnorm_file = args.vecnorm_file
    config_file = args.config_file
    n_test_samples = args.n_test_samples

    start_times = [_iso_to_float(ts) for ts in VOYAGE_START_TIMES]
    model_path = pathlib.Path(model_dir) / model_file
    norm_stats_path = pathlib.Path(model_dir) / vecnorm_file
    config_path = pathlib.Path(model_dir) / config_file

    print(f"Loading model from: {model_path}")
    print(f"Loading VecNormalize stats from: {norm_stats_path}")
    print(f"Loading config from: {config_path}")

    cfg = get_config(config_file=config_path)
    env_config = EnvConfig(**cfg.env_config)

    # for eval, adjust the config.state.min_time and config.state.max_time to be within
    # the evaluation start times / original start and end bounds
    env_config.state.min_time = "2023-10-05T06:00:00"
    env_config.state.max_time = "2023-12-01T06:00:00"
    print(f"state.min_time: {env_config.state.min_time}")
    print(f"state.max_time: {env_config.state.max_time}")

    fuel_model = XGBoostFuelModel(
        xgb_model_path=cfg.model.fuel_model_path,
        fixed_features=dict(cfg.data.fixed_features),
    )
    weather_querier = CopernicusWeatherQuerier(
        data_version=cfg.data.version,
        load_into_memory=cfg.data.load_into_memory,
        use_chunking=cfg.data.use_chunking,
    )
    land_checker = GlobalLandMaskChecker()

    def make_shiproute_env():
        EnvClass = ENV_MAP[env_config.env_type.lower()]
        print(f"Creating the base environment (type {EnvClass}) ...")

        return EnvClass(
            config=env_config,
            environment_interface=weather_querier,
            fuel_model=fuel_model,
            land_checker=land_checker,
            renderer=None,
        )

    norm_wrapper = None
    if norm_stats_path is not None:
        norm_wrapper = VecNormalize.load(
            norm_stats_path, DummyVecEnv([make_shiproute_env])
        )
        norm_wrapper.training = False
        norm_wrapper.norm_reward = False

    rl_agent = sb3.PPO.load(model_path)
    env = make_shiproute_env()
    renderer = renderer_factory("rich")(config=env_config)

    ep_stats_list = []

    for i, start_time in enumerate(start_times):
        print(f"\nStarting evaluation for start time: {start_time}")
        reward = sail_route(start_time, rl_agent, env, norm_wrapper)
        trajectory = env.trajectory
        ep_stats = env.episode_stats
        ep_stats_list.append(extract_stats(ep_stats))
        print(f"Finished with reward: {reward}")

        # save the best trajectory
        out_dir = pathlib.Path(model_dir) / "evaluation"
        traj_fname = out_dir / f"trajectory_{i + 1}_{int(start_time)}_agent.pkl"
        os.makedirs(out_dir, exist_ok=True)
        with open(traj_fname, "wb") as f:
            pickle.dump(trajectory, f)

        renderer.render_frame(trajectory)
        fig = renderer.fig
        try:
            fname = out_dir / f"trajectory_{i + 1}_{int(start_time)}_agent.png"
            fig.savefig(fname, dpi=150)
        except Exception as e:
            print(f"Could not save trajectory snapshot: {e}")
        print("Saved evaluation artifacts to:", out_dir)

    # general evaluation
    print("\nStarting general evaluation...")
    for it in range(n_test_samples):
        reward = sail_route(None, rl_agent, env, norm_wrapper, seed=it)
        ep_stats = env.episode_stats
        ep_stats_list.append(extract_stats(ep_stats))
        if it % 10 == 0:
            print(f"   {it + 1}/{n_test_samples}")

    # save the evaluation stats to a CSV file
    ep_stats_df = pd.DataFrame(ep_stats_list)
    ep_stats_desc = ep_stats_df.describe()

    # save the stats to a CSV file
    stats_fname = out_dir / "evaluation_stats.csv"
    ep_stats_df.to_csv(stats_fname, index=False)
    desc_fname = out_dir / "evaluation_stats_description.csv"
    ep_stats_desc.to_csv(desc_fname)

    print("Evaluation complete.\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--model-file", type=str, default="final_model.zip")
    parser.add_argument("--vecnorm-file", type=str, default="final_env.pkl")
    parser.add_argument("--config-file", type=str, default="_run_config.yaml")
    parser.add_argument("--n-test-samples", type=int, default=50)

    args = parser.parse_args()
    main(args)

    # python3 scripts/eval_agent.py --model-dir "artifacts/ppo_GBIMM-SEGOT_experiments/run_20250531-212004_PPO[cont;wx;fcst]"
    # python3 scripts/eval_agent.py --model-dir "artifacts/ppo_GBIMM-SEGOT_experiments/run_20250531-210830_PPO[cont;wx]"
    # python3 scripts/eval_agent.py --model-dir "artifacts/ppo_GBIMM-SEGOT_experiments/run_20250531-162022_PPO[cont;base]/finetune[1697088060]_PPO[cont;base;norm]"

    # python3 scripts/eval_agent.py --model-dir "artifacts/ppo_GBIMM-SEGOT_experiments/run_20250531-210830_PPO[cont;wx]"

    # python3 scripts/eval_agent.py --model-dir "artifacts/ppo_GBIMM-SEGOT_experiments/run_20250531-210830_PPO[cont;wx]"
    # python3 scripts/eval_agent.py --model-dir "artifacts/ppo_GBIMM-SEGOT_experiments/run_20250531-212004_PPO[cont;wx;fcst]"

    # python3 scripts/eval_agent.py
