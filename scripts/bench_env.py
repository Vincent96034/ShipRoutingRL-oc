# bench_env.py
import os
import time
import logging

from core.config import get_config
from core.env import ShipRouteEnv
from core.env_config import EnvConfig
from core.services import (
    CopernicusWeatherQuerier,
    GlobalLandMaskChecker,
    XGBoostFuelModel,
)
from core.utils import setup_logging

setup_logging()
perf_logger = logging.getLogger("core.profiler")

# Set up logging


os.environ["CONFIG_SRC"] = "configs/agents/ppo.yaml"
config = get_config()
env_config = EnvConfig(**config.env_config)

fuel_model = XGBoostFuelModel(
    xgb_model_path=config.model.fuel_model_path,
    fixed_features=dict(config.data.fixed_features),
)
weather_querier = CopernicusWeatherQuerier(
    data_version=config.data.version, use_chunking=True, load_into_memory=True
)
land_checker = GlobalLandMaskChecker()


def make_base_env():
    return ShipRouteEnv(
        config=env_config,
        environment_interface=weather_querier,
        fuel_model=fuel_model,
        land_checker=land_checker,
        renderer=None,
        use_batched_physics=True,  # config.training.use_batched_physics,
    )


env = make_base_env()

print("Starting environment benchmark...")
perf_logger.info("\n\n\nStarting environment benchmark...")
N = 2000
obs, _ = env.reset()
t0 = time.perf_counter()
for _ in range(N):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    if term or trunc:
        env.reset()
    perf_logger.info(f"Step completed: {_ + 1}/{N}, Reward: {r}, Info: {info}")
t1 = time.perf_counter()
print(f"{N / (t1 - t0):.1f} steps/s")

# save the results
results_dir = "artifacts/benchmarks/env.txt"
os.makedirs(os.path.dirname(results_dir), exist_ok=True)
with open(results_dir, "a") as f:
    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}, {N / (t1 - t0):.1f} steps/s\n")

# run:
# python scripts/bench_env.py
