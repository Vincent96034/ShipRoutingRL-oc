#!/usr/bin/env python3
import argparse
import os
import time
import logging
import shutil

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
import stable_baselines3

from core.utils import setup_logging, log_timing
from core.config import get_config
from core.env_config import EnvConfig
from core.env.environment import ShipRouteEnv, ShipRouteWeatherFcstEnv
from core.services import (
    CopernicusWeatherQuerier,
    GlobalLandMaskChecker,
    XGBoostFuelModel,
)
from core.callbacks import CustomMetricsCallback
from core.env.rendering import renderer_factory


ENV_MAP = dict(base=ShipRouteEnv, base_wx=ShipRouteWeatherFcstEnv)
logger = logging.getLogger(__name__)


def _save_src_cfg(path: str, saving_base_dir: str):
    """Copy the yaml of the resume-config for later reproducibility."""
    if os.path.isfile(path):
        shutil.copy(path, os.path.join(saving_base_dir, "_run_config.yaml"))


def load_vecnormalize(norm_path: str, venv):
    """Load a saved VecNormalize and re-attach a fresh venv."""
    vec_normalize = VecNormalize.load(norm_path, venv=venv)
    # vec_normalize.set_venv(venv)
    vec_normalize.training = True  # we *are* updating stats again
    vec_normalize.norm_reward = True  # safer for fine-tune
    return vec_normalize


def build_envs(env_config: EnvConfig, weather_querier, fuel_model, land_checker):
    """Closure that recreates identical envs (only start-time differs via config)."""

    def _make_base_env():
        EnvClass = ENV_MAP[env_config.env_type.lower()]
        return EnvClass(
            config=env_config,
            environment_interface=weather_querier,
            fuel_model=fuel_model,
            land_checker=land_checker,
            renderer=None,
        )

    def _make_training_env():
        env = _make_base_env()
        return Monitor(env, filename=None)

    def _make_eval_env():
        env = _make_base_env()
        return Monitor(env, filename=None, allow_early_resets=True)

    return _make_training_env, _make_eval_env


@log_timing("resume_training")
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_dir", required=True)
    parser.add_argument("--config_src", default=None)
    parser.add_argument("--run_name", default=None)
    args = parser.parse_args()

    setup_logging()
    logger.info("Starting RESUME script …")

    config_path = args.config_src
    if not config_path:
        config_path = os.path.join(args.pretrained_dir, "_run_config.yaml")

    config = get_config(config_file=config_path)
    env_config = EnvConfig(**config.env_config)

    ts = time.strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"resume_{ts}"
    saving_base_dir = os.path.join(args.pretrained_dir, run_name)
    os.makedirs(saving_base_dir, exist_ok=True)
    _save_src_cfg(config_path, saving_base_dir)

    fuel_model = XGBoostFuelModel(
        xgb_model_path=config.model.fuel_model_path,
        fixed_features=dict(config.data.fixed_features),
    )
    weather_querier = CopernicusWeatherQuerier(
        data_version=config.data.version,
        load_into_memory=config.data.load_into_memory,
        use_chunking=config.data.use_chunking,
    )
    land_checker = GlobalLandMaskChecker()

    make_train_env, make_eval_env = build_envs(
        env_config, weather_querier, fuel_model, land_checker
    )

    # Re-attach saved VecNormalize to *fresh* env
    raw_train_vec = DummyVecEnv(
        [make_train_env for _ in range(env_config.n_train_envs)]
    )

    norm_path = os.path.join(args.pretrained_dir, "final_env.pkl")
    if os.path.exists(norm_path):
        train_vec_env = load_vecnormalize(norm_path, raw_train_vec)
        logger.info("Loaded VecNormalize from disk.")
    else:
        train_vec_env = raw_train_vec
        logger.warning("No VecNormalize found - continuing without it.")

    # Load the pre-trained agent
    model_path = os.path.join(args.pretrained_dir, "final_model.zip")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Could not find {model_path}")

    model = stable_baselines3.PPO.load(
        model_path,
        env=train_vec_env,
        tensorboard_log=config.monitoring.log_dir,
    )
    logger.info(f"Loaded model from {model_path}")

    # shrink lr & clip for safer fine-tune
    if hasattr(config, "finetune"):
        model.lr_schedule = lambda _: float(config.finetune.get("learning_rate", 5e-5))
        model.clip_range = float(config.finetune.get("clip_range", 0.05))

    callbacks = []

    # Custom Callback for logging metrics
    Renderer = renderer_factory(renderer_key=config.monitoring.renderer)
    if Renderer is not None:
        renderer_kwargs = {}
        if hasattr(config.monitoring, "renderer_kwargs"):
            renderer_kwargs = config.monitoring.renderer_kwargs
        renderer = Renderer(config=env_config, **renderer_kwargs)
    else:
        renderer = None
    custom_metrics_cb = CustomMetricsCallback(
        snapshot_freq_episodes=config.monitoring.snapshot_freq_episodes,
        verbose=config.monitoring.verbose,
        renderer=renderer,
        out_dir=os.path.join(saving_base_dir, "renders"),
        save_figs=config.monitoring.save_figs,
        save_traj=config.monitoring.save_traj,
    )
    callbacks.append(custom_metrics_cb)

    ckpt_dir = os.path.join(saving_base_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    callbacks.append(
        CheckpointCallback(
            save_freq=config.saving.checkpoint_freq,
            save_path=ckpt_dir,
            name_prefix="ship_agent_resume",
            save_vecnormalize=True,
        )
    )

    if config.eval.eval_freq > 0:
        eval_env = DummyVecEnv([make_eval_env for _ in range(config.eval.n_eval_envs)])
        eval_env = VecNormalize(
            eval_env,
            training=False,
            norm_obs=env_config.norm_obs,
            norm_reward=False,
        )
        callbacks.append(
            EvalCallback(
                eval_env,
                best_model_save_path=os.path.join(saving_base_dir, "best_model"),
                log_path=os.path.join(saving_base_dir, "eval_results"),
                eval_freq=config.eval.eval_freq,
                n_eval_episodes=config.eval.n_eval_episodes,
                deterministic=True,
                render=False,
            )
        )

    # Fine-tune
    logger.info("Beginning fine-tune …")
    model.learn(
        total_timesteps=config.training.total_timesteps,
        reset_num_timesteps=False,  # keep global step for tensorboard
        progress_bar=True,
        tb_log_name=f"{config.monitoring.log_name or 'resume'}",
        callback=CallbackList(callbacks),
    )

    logger.info("Fine-tune complete - saving …")
    model.save(os.path.join(saving_base_dir, "final_model"))
    train_vec_env.save(os.path.join(saving_base_dir, "final_env.pkl"))
    logger.info(f"All done. Artefacts in {saving_base_dir}")


if __name__ == "__main__":
    main()

    # python3 scripts/resume_agent.py --pretrained_dir "artifacts/ppo_GBIMM-SEGOT_experiments/run_20250531-162022_PPO[cont;base]" --config_src "configs/experiments/exp_base_finetune.yaml" --run_name "finetune[1697088060]_PPO[cont;base;overdue]"
    # python3 scripts/resume_agent.py --pretrained_dir "artifacts/ppo_GBIMM-SEGOT_staging/run_20250604-125904"
