# --- rl.config.py ---
import yaml
from typing import List, Literal, Tuple, Union, Any
from pydantic import BaseModel, Field
import numpy as np

from core.common.geo_utils import Coordinates

LARGE_NUM = 9e10


class ObservationSpaceConfig(BaseModel):
    start_coords_deg: Coordinates = Field(
        default_factory=lambda: Coordinates(53.67, 0.46, unit="deg")
    )
    end_coords_deg: Coordinates = Field(
        default_factory=lambda: Coordinates(57.92, 10.58, unit="deg")
    )
    min_time: str = "2023-10-05T06:00:00"
    max_time: str = "2023-12-01T06:00:00"
    min_lon: float = -2.0
    max_lon: float = 12.0
    min_lat: float = 52.0
    max_lat: float = 60.0
    dtype: Any = np.float64
    voyage_deadline_hours: float = 24.0
    max_episode_duration_hours: float = 60.0
    destination_threshold_km: float = 7.0

    # Duration (in hours) of discrete steps for integrating fuel usage. Path segments are
    # divided into these intervals for weather lookups. In the default action case, the
    # distance traveled is 5km (main_axis_progress_km) and the speed is 8 m/s. This means
    # (5000m) / (8m/s) = 625 s = 10.25 min. Integration time should be set to slightly
    # longer than the middle of this time interval to ensure that the weather data is not
    # queried too often. Setting to 6 min.
    integration_dt_hours: float = 0.1
    forecast_interval_sec: int = 21600  # 6 hours


class DiscreteActionParams(BaseModel):
    type: Literal["discrete"] = "discrete"

    perpendicular_offsets_km: List[float] = Field(
        default_factory=lambda: [-5.0, -2.5, 0.0, 2.5, 5.0]
    )
    discrete_speeds_mps: List[float] = Field(
        default_factory=lambda: [7.0, 8.0, 9.0, 10.0, 11.0]
    )


class ContinuousActionParams(BaseModel):
    type: Literal["continuous"] = "continuous"

    perpendicular_offset_bounds_km: Tuple[float, float] = Field(default=(-10.0, 10.0))
    speed_bounds_mps: Tuple[float, float] = Field(default=(5.0, 12.0))


class ActionSpaceConfig(BaseModel):
    action_space_type: Literal["discrete", "continuous"] = "discrete"
    primary_axis_type: Literal["auto", "latitude", "longitude"] = "longitude"
    main_axis_progress_km: float = 5.0

    # Action space can be discrete or continuous
    handler_params: Union[DiscreteActionParams, ContinuousActionParams] = Field(
        default_factory=DiscreteActionParams, discriminator="type"
    )


class RewardConfig(BaseModel):
    fuel_penalty: float = -1.0  # per kg of fuel consumed
    time_penalty: float = -100  # per hour of time taken
    step_penalty: float = 0.0  # penalty for each step taken
    overdue_penalty: float = -100.0  # penalty for each hour overdue
    land_penalty: float = -900_000.0  # penalty for colliding with land
    destination_reward: float = 70_000.0  # reward for reaching destination


class EnvConfig(BaseModel):
    norm_obs: bool = True
    norm_reward: bool = True
    env_type: str = "base"
    use_batched_physics: bool = True
    horizon_steps: int = 2
    weather_var_configs: dict = {}
    patch_size: Tuple[int, int] = (10, 10)
    n_train_envs: int = 1

    state: ObservationSpaceConfig = Field(default_factory=ObservationSpaceConfig)
    action: ActionSpaceConfig = Field(default_factory=ActionSpaceConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)

    class Config:
        frozen = True

    @classmethod
    def load_from_yaml(cls, filepath: str) -> "EnvConfig":
        with open(filepath, "r") as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)
