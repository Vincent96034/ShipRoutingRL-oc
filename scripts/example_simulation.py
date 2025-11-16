"""
Minimal end-to-end example that runs the environment with mock services only.

This script avoids any external datasets by wiring in a constant weather
provider and the built-in MockShipFuelModel. It is meant as the quickest way
to verify that the gym environment works out of the box.
"""

from __future__ import annotations

from core.env import ShipRouteEnv
from core.env_config import EnvConfig
from core.services import GlobalLandMaskChecker, MockShipFuelModel
from core.env.ship_physics import EnvironmentInterface
from core.common.types import Coordinates


class ConstantWeather(EnvironmentInterface):
    """Simple weather provider returning fixed but realistic-looking values."""

    def __init__(self):
        self.payload = {
            "waves_hs": 1.2,  # meters
            "waves_dp": 210.0,  # degrees the waves are coming from
            "wind_u": 4.0,  # m/s towards East
            "wind_v": 2.0,  # m/s towards North
            "current_u": 0.3,
            "current_v": 0.1,
        }

    def load(self) -> None:
        """Nothing to load – interface provided for compatibility."""

    def get(self, coords_deg: Coordinates, time: float) -> dict:
        return dict(self.payload)

    def get_batch(
        self,
        coords_deg_list,
        time_list,
    ):
        """Return a payload per query so batched physics works."""
        return [dict(self.payload) for _ in coords_deg_list]


def run_episode(env: ShipRouteEnv, seed: int = 0) -> float:
    obs, _ = env.reset(seed=seed)
    terminated = False
    truncated = False
    total_reward = 0.0

    while not (terminated or truncated):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
    return total_reward


def main():
    env_config = EnvConfig()
    env = ShipRouteEnv(
        config=env_config,
        environment_interface=ConstantWeather(),
        fuel_model=MockShipFuelModel(),
        land_checker=GlobalLandMaskChecker(),
        renderer=None,
    )

    for ep in range(3):
        reward = run_episode(env, seed=ep)
        print(f"Episode {ep + 1} reward: {reward:.2f}")


if __name__ == "__main__":
    main()
