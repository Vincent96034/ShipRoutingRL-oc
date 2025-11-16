# --- environment.py ---
import math
import logging
from typing import Optional

import numpy as np
import gymnasium as gym

from core.utils import setup_logging, log_timing
from core.env_config import EnvConfig
from core.env.action_handlers import get_action_handler
from core.common.types import Step, State, Episode, RewardComponents, Coordinates
from core.common.geo_utils import haversine_distance_km
from core.env.rendering import EmptyRenderer, Renderer
from core.services import (
    GlobalLandMaskChecker,
    WeatherQuerier,
    MockShipFuelModel,
)
from core.env.ship_physics import (
    ShipPhysics,
    FuelConsumptionModel,
    EnvironmentInterface,
    LandChecker,
)

setup_logging()
logger = logging.getLogger(__name__)
_dbg = logger.isEnabledFor(logging.DEBUG)


class ShipRouteEnv(gym.Env):
    metadata = {"render_fps": 4}

    def __init__(
        self,
        config: EnvConfig,
        environment_interface: EnvironmentInterface = WeatherQuerier(),
        fuel_model: FuelConsumptionModel = MockShipFuelModel(),
        land_checker: LandChecker = GlobalLandMaskChecker(),
        renderer: Optional[Renderer] = EmptyRenderer(),
    ):
        super().__init__()
        self.config = config
        self.action_handler = get_action_handler(config.action)
        self.renderer = renderer
        if renderer is None:
            self.renderer = EmptyRenderer()

        # Initialize ship physics
        self.ship_physics = ShipPhysics(
            config=config,
            action_handler=self.action_handler,
            env_if=environment_interface,
            fuel_model=fuel_model,
            land_checker=land_checker,
            use_batched=config.use_batched_physics,
        )

        self.action_space = self.action_handler.make_space()
        nav_low = np.array(
            [
                config.state.min_lat,
                config.state.min_lon,
                np.datetime64(config.state.min_time).astype(np.float64),
            ]
        )
        nav_high = np.array(
            [
                config.state.max_lat,
                config.state.max_lon,
                np.datetime64(config.state.max_time).astype(np.float64),
            ]
        )
        nav_space = gym.spaces.Box(low=nav_low, high=nav_high, dtype=config.state.dtype)
        self.observation_space = gym.spaces.Dict({"nav": nav_space})

        # buffers
        self._nav_buf = np.zeros((3,), dtype=config.state.dtype)

        # Internal state variables
        self.current_state = None
        self.current_step = None
        self.episode_stats = None
        self.trajectory = []

        logger.debug(
            f"Initialized ShipRouteEnv with config: {self.config}, "
            f"action space: {self.action_space}, observation space: {self.observation_space}"
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if _dbg:
            logger.debug("Resetting environment...")

        # maximum duration of an episode: after this time, the episode is truncated
        max_ep_dur = self.config.state.max_episode_duration_hours * 3600.0
        # max_start_ts: the latest time when the episode can start to not be out of bounds
        max_start_ts = self.observation_space["nav"].high[2] - max_ep_dur
        # min_start_ts: the earliest time = just minimum time in the observation space
        min_start_ts = self.observation_space["nav"].low[2]

        if options and "start_time" in options:
            # If a specific start time is provided in options, use it
            ts = options["start_time"]
            if not isinstance(ts, (int, float)):
                raise ValueError(
                    f"Provided start time {ts} must be a number (int or float)"
                )
            if not (min_start_ts <= ts <= max_start_ts):
                raise ValueError(
                    f"Provided start time {ts} is out of bounds "
                    f"({min_start_ts}, {max_start_ts})"
                )
        else:
            # Randomly select a start time within the allowed range
            ts = self.np_random.uniform(min_start_ts, max_start_ts)

        max_ts_soft = ts + self.config.state.voyage_deadline_hours * 3600.0
        max_ts_hard = ts + max_ep_dur
        start_coords_rad = self.config.state.start_coords_deg.to_rad()
        end_coords_rad = self.config.state.end_coords_deg.to_rad()

        # Reset internal state
        self.current_state = State(
            time=ts,
            current_coords_rad=start_coords_rad,
        )
        self.current_step = Step(
            t=0,
            state=self.current_state,
            action=None,
            # default values are initialized automatically
        )
        self.episode_stats = Episode(
            step_count=0,
            start_coords_rad=start_coords_rad,
            end_coords_rad=end_coords_rad,
            start_time=ts,
            deadline_soft_time=max_ts_soft,
            deadline_hard_time=max_ts_hard,
            # default values are initialized automatically
        )

        self.trajectory = [self.current_step]
        if _dbg:
            logger.debug("Environment reset. Initial Step: %s", self.current_step)

        self.render()
        return self._get_obs(), self._get_info()

    def compute_episode_reward(
        self, fuel_kg, delta_t_h, overdue_h, reached_dest, collision
    ):
        reward_cfg = self.config.reward
        reward_components = RewardComponents(
            fuel=reward_cfg.fuel_penalty * fuel_kg,
            time=reward_cfg.time_penalty * delta_t_h,
            step=reward_cfg.step_penalty,
            overdue=reward_cfg.overdue_penalty * max(overdue_h, 0.0),
            destination=reward_cfg.destination_reward if reached_dest else 0.0,
            collision=reward_cfg.land_penalty if collision else 0.0,
        )
        return reward_components.total(), reward_components

    @log_timing("env_step")
    def step(self, action):
        """Refactored step method using the ShipPhysics class."""
        prior_step = self.current_step
        new_t = prior_step.t + 1
        if _dbg:
            logger.debug(f"Taking step with action: {action}")
            logger.debug(
                f"Prior step (before taking action) at t={new_t}: {prior_step}"
            )

        # propagate the ship physics: calculate new state, fuel consumption, etc.
        physics_result = self.ship_physics.propagate(
            prior_step=prior_step,
            action_vec=action,
            episode_info=self.episode_stats,
        )
        new_state = physics_result.new_state

        reward, rc = self.compute_episode_reward(
            fuel_kg=physics_result.fuel_consumed_kg,
            delta_t_h=physics_result.delta_t_hours,
            overdue_h=physics_result.overdue_hours,
            reached_dest=physics_result.is_at_destination,
            collision=physics_result.is_on_land,
        )

        terminated = physics_result.is_at_destination or physics_result.is_on_land
        truncated = bool(new_state.time > self.episode_stats.deadline_hard_time)

        new_step = Step(
            t=new_t,
            state=physics_result.new_state,
            action=physics_result.action_result,
            terminated=terminated,
            truncated=truncated,
            reward=reward,
            fuel_consumed=physics_result.fuel_consumed_kg,
            time_taken=physics_result.delta_t_hours,
            distance_travelled=physics_result.distance_travelled_km,
            reward_components=rc,
            exec_info=physics_result.exec_info,
        )
        if _dbg:
            logger.debug("Physics result: %s", physics_result)
            logger.debug("Reward: %s, Components: %s", reward, rc)
            logger.debug(
                "new time: %s, hard deadline: %s",
                new_state.time,
                self.episode_stats.deadline_hard_time,
            )
            logger.debug("New step: %s", new_step)

        # Update episode stats
        self.episode_stats.step_count += 1
        self.episode_stats.distance_total += physics_result.distance_travelled_km
        self.episode_stats.time_total += physics_result.delta_t_hours
        self.episode_stats.fuel_total += physics_result.fuel_consumed_kg
        self.episode_stats.reward_total += reward
        self.episode_stats.reward_components_total += rc
        self.episode_stats.speed_sum += physics_result.action_result.speed_mps

        # Update current state and step
        self.current_state = physics_result.new_state
        self.current_step = new_step
        self.trajectory.append(new_step)

        self.render()
        return (
            self._get_obs(),
            reward,
            terminated,
            truncated,
            self._get_info(add_trajectory=terminated or truncated),
        )

    def render(self):
        if not self.renderer:
            logger.warning("Renderer not set up. Skipping rendering.")
            return
        if not self.renderer.is_setup:
            self.renderer.setup()
        self.renderer.render_frame(self.trajectory)

    def close(self):
        if self.renderer:
            self.renderer.close()
            self.renderer = None
        logger.debug("ShipRouteEnv closed.")

    def _get_obs(self):
        lat = math.degrees(self.current_state.current_coords_rad.lat)
        lon = math.degrees(self.current_state.current_coords_rad.lon)
        ts = self.current_state.time

        # clip navigation values to observation space limits
        self._nav_buf[0] = np.clip(
            lat,
            self.observation_space["nav"].low[0],
            self.observation_space["nav"].high[0],
        )
        self._nav_buf[1] = np.clip(
            lon,
            self.observation_space["nav"].low[1],
            self.observation_space["nav"].high[1],
        )
        self._nav_buf[2] = np.clip(
            ts,
            self.observation_space["nav"].low[2],
            self.observation_space["nav"].high[2],
        )
        return {"nav": self._nav_buf}

    def _get_info(self, add_trajectory=False):
        """
        Get information about the current state of the environment.

        Returns:
            dict: Dictionary with information about the current state
        """
        # Calculate distance to destination
        dist_to_dest = haversine_distance_km(
            self.current_state.current_coords_rad,
            self.config.state.end_coords_deg.to_rad(),
        )

        # Get current coordinates and time
        current_coords_rad = self.current_state.current_coords_rad
        current_coords_deg = current_coords_rad.to_deg()
        current_time_ts = self.current_state.time
        mean_speed_mps = (
            self.episode_stats.speed_sum / self.episode_stats.step_count
            if self.episode_stats.step_count > 0
            else 0.0
        )

        info = {
            # Current state information
            "step_t_idx": self.current_step.t,
            "distance_to_destination_km": dist_to_dest,
            "current_position_rad": current_coords_rad,
            "current_position_deg": current_coords_deg,
            "current_time_ts": current_time_ts,
            # Current step's details
            "step_fuel_consumed_kg": self.current_step.fuel_consumed,
            "step_time_taken_hours": self.current_step.time_taken,
            "step_distance_travelled_km": self.current_step.distance_travelled,
            "step_reward": self.current_step.reward,
            "step_reward_components": self.current_step.reward_components,
            "step_exec_info": self.current_step.exec_info,
            # Current episode running totals
            "ep_step_count": self.episode_stats.step_count,
            "ep_distance_total_km": self.episode_stats.distance_total,
            "ep_time_total_hours": self.episode_stats.time_total,
            "ep_fuel_total_kg": self.episode_stats.fuel_total,
            "ep_reward_total": self.episode_stats.reward_total,
            "ep_reward_comp_total": self.episode_stats.reward_components_total,
            "ep_deadline_time": self.episode_stats.deadline_soft_time,
            "ep_mean_speed_mps": mean_speed_mps,
        }
        if add_trajectory:
            info["trajectory"] = self.trajectory

        return info


class ShipRouteWeatherFcstEnv(ShipRouteEnv):
    """Environment that uses weather forecasts in observation space.

    Observation space includes:
    - Navigation part: (lat, lon, time)
    - Weather part: (T, F, H, W) where:
        - T = number of forecast time slices
        - F = number of weather variables (e.g., wind_u, wind_v)
        - H, W = dimensions of the fixed grid patch (hight, width)
    """

    def __init__(
        self,
        config: EnvConfig,
        environment_interface: EnvironmentInterface = WeatherQuerier(),
        fuel_model: FuelConsumptionModel = MockShipFuelModel(),
        land_checker: LandChecker = GlobalLandMaskChecker(),
        renderer: Optional[Renderer] = EmptyRenderer(),
        **kwargs,
    ):
        super().__init__(
            config=config,
            environment_interface=environment_interface,
            fuel_model=fuel_model,
            land_checker=land_checker,
            renderer=renderer,
            **kwargs,
        )

        self.T = config.horizon_steps  # number of time slices
        self.vars = config.weather_var_configs.keys()
        self.weather_scales = list(config.weather_var_configs.values())
        self.F = len(self.vars)  # F: number of weather variables
        self.C = self.F + 1  # C: number of channels (weather vars + mask)
        self.H, self.W = tuple(config.patch_size)  # patch grid dims

        # Precompute your fixed grid of lat/lon offsets or absolute coords:
        # e.g. self.grid_lats: (H,W) array, self.grid_lons: (H,W) array
        self.grid_lats, self.grid_lons = self._make_grid_mesh(config=config)

        # weather part (T,F,H,W) floats
        wx_low = -np.inf * np.ones((self.T, self.C, self.H, self.W), dtype=np.float32)
        wx_high = np.inf * np.ones((self.T, self.C, self.H, self.W), dtype=np.float32)
        self.observation_space.spaces["wx"] = gym.spaces.Box(wx_low, wx_high)

        # buffers
        self._wx_buf = np.zeros((self.T, self.C, self.H, self.W), dtype=np.float32)

    def _make_grid_mesh(self, config):
        """Build two (H,W) arrays of lat and long covering the fixed North Sea area."""
        lats = np.linspace(config.state.min_lat, config.state.max_lat, self.H)
        lons = np.linspace(config.state.min_lon, config.state.max_lon, self.W)
        return np.meshgrid(lats, lons, indexing="ij")

    def _fill_wx_buffer(self):
        # filling weather buffer
        now = self.current_state.time
        coords_list = []
        times_list = []
        for ti, _ in enumerate(range(self.T)):
            t_query = now + ti * self.config.state.forecast_interval_sec
            for i in range(self.H):
                for j in range(self.W):
                    coords_list.append(
                        Coordinates(
                            lat=self.grid_lats[i, j],
                            lon=self.grid_lons[i, j],
                            unit="deg",
                        )
                    )
                    times_list.append(t_query)
        # query the environment interface for weather data in the grid space
        batch_wdict = self.ship_physics.env_if.get_batch(
            coords_deg_list=coords_list, time_list=times_list
        )  # List[Dict[str, Any]]
        # reshape into the wx buffer
        for fi, var in enumerate(self.vars):
            flat = np.array([d[var] for d in batch_wdict], dtype=np.float32)
            flat = np.nan_to_num(flat, nan=0.0)  # land areas can have NaN values
            flat = flat.reshape(self.T, self.H, self.W)
            self._wx_buf[:, fi, :, :] = flat / self.weather_scales[fi]

        # fill the mask channel where the ship is located
        ship_coords = self.current_state.current_coords_rad.to_deg()
        # compute squared‐distance to each grid: grid_lats, grid_lons are (H,W) arrays
        dist2 = (self.grid_lats - ship_coords.lat) ** 2 + (
            self.grid_lons - ship_coords.lon
        ) ** 2
        i, j = np.unravel_index(np.argmin(dist2), dist2.shape)
        # make a zero mask, set the ship cell to 1
        mask = np.zeros((self.H, self.W), dtype=np.float32)
        mask[i, j] = 1.0
        self._wx_buf[:, self.F, :, :] = mask  # shape (T,)
        return self._wx_buf

    def _get_obs(self):
        obs = super()._get_obs()  # returns {"nav": ... } and fills self._nav_buf
        wx_buf = self._fill_wx_buffer()  # fills self._wx_buf
        obs["wx"] = wx_buf  # add weather buffer to the observation dict
        return obs  # returns {"nav": ..., "wx": ...}

    def reset(self, *args, **kwargs):
        # resets the environment (episode, state, ...)
        _, info = super().reset(*args, **kwargs)
        # immediately wrap nav-only obs into dict + fill weather
        full_obs = self._get_obs()
        return full_obs, info
