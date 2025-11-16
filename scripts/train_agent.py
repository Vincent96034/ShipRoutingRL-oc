import os
import time
import shutil
import logging

import matplotlib

matplotlib.use("Agg")

import numpy as np
import stable_baselines3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import (
    NormalActionNoise,
    OrnsteinUhlenbeckActionNoise,
)
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)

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

setup_logging()
logger = logging.getLogger(__name__)

ENV_MAP = dict(base=ShipRouteEnv, base_wx=ShipRouteWeatherFcstEnv)


def get_algo(algo_name: str):
    algo_map = {
        "ppo": stable_baselines3.PPO,
        "ddpg": stable_baselines3.DDPG,
        "td3": stable_baselines3.TD3,
    }
    if algo_name.lower() not in algo_map:
        raise ValueError(
            f"Algorithm {algo_name} is not supported. Use {list(algo_map.keys())}."
        )
    return algo_map[algo_name.lower()]


def get_noise_class(noise_type: str):
    noise_classes = {
        "normal": NormalActionNoise,
        "ou": OrnsteinUhlenbeckActionNoise,
    }
    if noise_type.lower() not in noise_classes:
        raise ValueError(
            f"Noise type {noise_type} is not supported. Use {list(noise_classes.keys())}."
        )
    return noise_classes[noise_type.lower()]


@log_timing("make_model")
def make_model(
    algo_name: str,
    env,
    hyperparams: dict,
    tensorboard_log: str = None,
    verbose: int = 1,
) -> stable_baselines3.common.base_class.BaseAlgorithm:
    """Factory to create any SB3 model by name, wiring up action_noise if needed."""
    ModelClass = get_algo(algo_name)
    algo_kwargs = hyperparams.copy()

    # Off-policy algorithms DDPG & TD3 accept action_noise
    if hyperparams.get("action_noise") is not None:
        action_noise_cfg = hyperparams["action_noise"]
        NoiseClass = get_noise_class(action_noise_cfg["type"])
        # env.action_space.shape → e.g. (n_actions,)
        mean = np.zeros(env.action_space.shape)
        sigma = np.ones(env.action_space.shape) * action_noise_cfg["sigma"]
        algo_kwargs["action_noise"] = NoiseClass(mean=mean, sigma=sigma)

    if tensorboard_log is not None:
        algo_kwargs["tensorboard_log"] = tensorboard_log
    algo_kwargs["verbose"] = verbose
    logger.info(f"Creating {algo_name} model with kwargs: {algo_kwargs}")
    return ModelClass(env=env, **algo_kwargs)


def _save_src_cfg(path: str, saving_base_dir: str):
    if os.path.isfile(path):
        shutil.copy(
            path,
            os.path.join(saving_base_dir, "_run_config.yaml"),
        )


def main():
    logger.info("Starting the training script...")
    ts = time.strftime("%Y%m%d-%H%M%S")
    config = get_config()
    env_config = EnvConfig(**config.env_config)
    saving_base_dir = f"{config.saving.artifact_dir}/run_{ts}/"
    os.makedirs(saving_base_dir, exist_ok=True)

    # save the config for versioning
    _save_src_cfg(path=config._cfg_src, saving_base_dir=saving_base_dir)

    # dependency injection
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

    def make_base_env():
        logger.info("Creating the base environment ...")
        EnvClass = ENV_MAP[env_config.env_type.lower()]

        return EnvClass(
            config=env_config,
            environment_interface=weather_querier,
            fuel_model=fuel_model,
            land_checker=land_checker,
            renderer=None,
        )

    def make_training_env():
        logger.info("Creating the training environment ...")
        env = make_base_env()
        log_dir_monitor = os.path.join(saving_base_dir, "monitor_logs")
        os.makedirs(log_dir_monitor, exist_ok=True)
        env = Monitor(
            env,
            filename=os.path.join(log_dir_monitor, "monitor"),
            info_keywords=(),
        )
        return env

    def make_eval_env():
        env = make_base_env()
        return Monitor(env, filename=None, allow_early_resets=True)

    train_vec_env = VecNormalize(
        DummyVecEnv([make_training_env for _ in range(env_config.n_train_envs)]),
        norm_obs=env_config.norm_obs,
        norm_reward=env_config.norm_reward,
    )
    logger.info("Created the training environment.")

    # setup callbacks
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

    # checkpoint callback
    if config.saving.checkpoint_freq > 0:
        checkpoint_save_path = os.path.join(saving_base_dir, "checkpoints/")
        os.makedirs(checkpoint_save_path, exist_ok=True)
        checkpoint_callback = CheckpointCallback(
            save_freq=config.saving.checkpoint_freq,
            save_path=checkpoint_save_path,
            name_prefix="ship_agent_ckpt",
            save_vecnormalize=True,
        )
        callbacks.append(checkpoint_callback)

    if config.eval.eval_freq > 0:
        # evaluation callback
        eval_vec = DummyVecEnv([make_eval_env for _ in range(config.eval.n_eval_envs)])
        eval_vec_env = VecNormalize(
            eval_vec,
            training=False,
            norm_obs=env_config.norm_obs,
            norm_reward=False,
        )
        eval_log_path = os.path.join(saving_base_dir, "eval_results")
        best_model_save_path = None
        if config.eval.save_best:
            best_model_save_path = os.path.join(saving_base_dir, "best_model")
            os.makedirs(best_model_save_path, exist_ok=True)
        os.makedirs(eval_log_path, exist_ok=True)
        eval_callback = EvalCallback(
            eval_vec_env,
            best_model_save_path=best_model_save_path,
            log_path=eval_log_path,
            eval_freq=config.eval.eval_freq,
            n_eval_episodes=config.eval.n_eval_episodes,
            deterministic=True,
            render=False,
        )
        callbacks.append(eval_callback)

    logger.info(f"Callbacks created: {callbacks}")
    callback_list = CallbackList(callbacks)

    hyperparams = config.hyperparameters
    if hasattr(config, "wx_feature_extractor") and config.wx_feature_extractor:
        from core.env.feature_extractor import WeatherCNNExtractor

        policy_kwargs = dict(
            features_extractor_class=WeatherCNNExtractor,
            features_extractor_kwargs=config.wx_feature_extractor,
        )
        if "policy_kwargs" in hyperparams and isinstance(
            hyperparams["policy_kwargs"], dict
        ):
            hyperparams["policy_kwargs"].update(policy_kwargs)
        else:
            hyperparams["policy_kwargs"] = policy_kwargs
        logger.info(f"Using weather CNN feature extractor: {policy_kwargs}")

    logger.info(f"creating {config.algo_name} model instance ...")
    model = make_model(
        algo_name=config.algo_name,
        env=train_vec_env,
        hyperparams=hyperparams,
        tensorboard_log=config.monitoring.log_dir,
        verbose=config.monitoring.verbose,
    )

    logger.info("Created model. Now training ...")
    logger.info(f"To view logs: tensorboard --logdir {config.monitoring.log_dir}")

    model.learn(
        total_timesteps=config.training.total_timesteps,
        progress_bar=True,
        tb_log_name=config.monitoring.log_name or config.algo_name,
        callback=callback_list,
    )

    if config.saving.save_model:
        logger.info("Training completed. Saving model and env ...")
        model.save(os.path.join(saving_base_dir, "final_model"))
        train_vec_env.save(os.path.join(saving_base_dir, "final_env.pkl"))


if __name__ == "__main__":
    main()
    # python3 scripts/train_agent.py --config_src=configs/agents/ppo.yaml
    # tensorboard --logdir=logs/sb3_experiments
