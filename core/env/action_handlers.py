# --- action_handlers.py ---
import math
import logging
from typing import Protocol

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from core.utils import setup_logging
from core.env_config import ActionSpaceConfig
from core.common.types import ActionResult, Step, Episode
from core.common import (
    get_bearing,
    get_destination_point,
    haversine_distance_km,
)

setup_logging()
logger = logging.getLogger(__name__)

EARTH_RADIUS_KM: float = 6371.0


class ActionHandler(Protocol):
    def make_space(self) -> gym.Space: ...
    def interpret_action(
        self, action: np.ndarray, step: Step, episode: Episode
    ) -> ActionResult: ...


class BaseGreatCircleActionHandler(ActionHandler):
    def _build_action_result(
        self,
        offset_km: float,
        speed_mps: float,
        step: Step,
        episode: Episode,
        action_raw: np.ndarray,
    ) -> ActionResult:
        current = step.state.current_coords_rad
        dest = episode.end_coords_rad

        bearing_to_dest = get_bearing(current, dest, normalize=True)

        center_next = get_destination_point(
            coords_rad=current,
            bearing_rad=bearing_to_dest,
            distance_km=self.main_axis_progress_km,
            earth_radius_km=self.earth_radius_km,
            normalize_lon=True,
        )

        # Apply perpendicular offset (right = +, left = – with azimuth convention)
        if math.isclose(offset_km, 0.0, abs_tol=1e-9):
            next_coords = center_next
        else:
            offset_dir = bearing_to_dest + math.copysign(math.pi / 2.0, offset_km)
            next_coords = get_destination_point(
                coords_rad=center_next,
                bearing_rad=offset_dir,
                distance_km=abs(offset_km),
                earth_radius_km=self.earth_radius_km,
                normalize_lon=True,
            )

        seg_dist_km = haversine_distance_km(
            current, next_coords, earth_radius_km=self.earth_radius_km
        )
        seg_head_rad = get_bearing(current, next_coords, normalize=True)
        seg_head_deg = math.degrees(seg_head_rad) % 360.0

        if speed_mps <= 1e-6:
            delta_t_h = float("inf")
            logger.warning("Chosen speed is %.3f m/s – delta_t set to ∞", speed_mps)
        else:
            delta_t_h = (seg_dist_km * 1000.0) / (speed_mps * 3600.0)

        logger.debug(
            "Offset=%.3f km, Speed=%.3f m/s → Dist=%.3f km, Head=%.2f°, Δt=%.3f h",
            offset_km,
            speed_mps,
            seg_dist_km,
            seg_head_deg,
            delta_t_h,
        )

        return ActionResult(
            action=action_raw,
            next_coords_rad=next_coords,
            speed_mps=speed_mps,
            heading_deg=seg_head_deg,
            delta_t_hours=delta_t_h,
            segment_distance_km=seg_dist_km,
            action_details={
                "chosen_perpendicular_offset_km": offset_km,
                "bearing_to_voyage_dest_deg": math.degrees(bearing_to_dest) % 360.0,
                "center_next_point_rad": center_next,
            },
        )


class DiscreteGCAH(BaseGreatCircleActionHandler):
    def __init__(self, config: ActionSpaceConfig):
        logger.debug(f"Initializing DiscreteGCAH with config: {config}")
        self.main_axis_progress_km = config.main_axis_progress_km
        self.perpendicular_offsets_km = np.array(
            config.handler_params.perpendicular_offsets_km
        )
        self.discrete_speeds_mps = np.array(config.handler_params.discrete_speeds_mps)
        self.num_perpendicular_choices = len(self.perpendicular_offsets_km)
        self.num_speed_choices = len(self.discrete_speeds_mps)
        self.earth_radius_km = EARTH_RADIUS_KM

    def make_space(self) -> gym.Space:
        action_space = spaces.MultiDiscrete(
            [self.num_perpendicular_choices, self.num_speed_choices]
        )
        logger.debug(f"Making discrete action space: {action_space}")
        return action_space

    def interpret_action(
        self, action: np.ndarray, step: Step, episode: Episode
    ) -> ActionResult:
        logger.debug(f"Interpreting discrete action: {action}, for step t={step.t}")

        chosen_offset_idx = int(action[0])
        chosen_speed_idx = int(action[1])
        chosen_offset_km = self.perpendicular_offsets_km[chosen_offset_idx]
        chosen_speed_mps = self.discrete_speeds_mps[chosen_speed_idx]

        return self._build_action_result(
            offset_km=chosen_offset_km,
            speed_mps=chosen_speed_mps,
            step=step,
            episode=episode,
            action_raw=action,
        )

    def _check_action(self, action: np.ndarray):
        if not isinstance(action, np.ndarray):
            raise ValueError("Action must be a numpy array.")
        if action.shape != (2,):
            raise ValueError(f"Action must be of shape (2,), got {action.shape}.")
        if not (0 <= action[0] < self.num_perpendicular_choices):
            raise ValueError(
                f"Action[0] (offset index) must be in range [0, "
                f"{self.num_perpendicular_choices - 1}), got {action[0]}."
            )
        if not (0 <= action[1] < self.num_speed_choices):
            raise ValueError(
                f"Action[1] (speed index) must be in range [0, "
                f"{self.num_speed_choices - 1}), got {action[1]}."
            )


class ContinuousGCAH(BaseGreatCircleActionHandler):
    """Action = [offset_km, speed_mps]  ─ both continuous.
    * offset_km  ∈ [offset_low_km,  offset_high_km]  (⊥ to the primary axis)
    * speed_mps  ∈ [speed_low_mps, speed_high_mps]

    Action Space is normalized to [-1.0, 1.0] for each dimension to improve training and
    allow action spaces that are not symmetric around 0.0 (e.g. speed_mps).
    """

    def __init__(self, config: ActionSpaceConfig):
        logger.debug("Initializing ContinuousActionHandler with config: %s", config)
        self.main_axis_progress_km = config.main_axis_progress_km
        hp = config.handler_params
        # handler_params must expose 2-element sequences with (min, max)
        self.offset_low_km, self.offset_high_km = map(
            float, hp.perpendicular_offset_bounds_km
        )
        self.speed_low_mps, self.speed_high_mps = map(float, hp.speed_bounds_mps)
        if self.offset_low_km > self.offset_high_km:
            raise ValueError(
                "perpendicular_offset_bounds_km must be ordered (low, high)"
            )
        if self.speed_low_mps > self.speed_high_mps:
            raise ValueError("speed_bounds_mps must be ordered (low, high)")
        self._low_vec_true = np.array(
            [self.offset_low_km, self.speed_low_mps], dtype=np.float32
        )
        self._high_vec_true = np.array(
            [self.offset_high_km, self.speed_high_mps], dtype=np.float32
        )
        self.earth_radius_km = EARTH_RADIUS_KM

    def make_space(self):
        """Continuous 2-D Box. Action space is normed to [-1.0, 1.0] for each dimension.
        The action is then translated to the actual range in interpret_action().
        """
        space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        logger.debug("Making continuous action space: %s", space)
        return space

    def interpret_action(
        self,
        action: np.ndarray,
        step: Step,
        episode: Episode,
    ) -> ActionResult:
        logger.debug("Interpreting continuous action: %s for step t=%s", action, step.t)
        self._check_action(action)

        # translate action from [-1.0, 1.0] to the true range
        action_true_range = self._low_vec_true + (action + 1.0) * 0.5 * (
            self._high_vec_true - self._low_vec_true
        )
        # Clip (SB3 normally does this already, but be defensive)
        action_clipped = np.clip(
            action_true_range, self._low_vec_true, self._high_vec_true
        )

        offset_km = float(action_clipped[0])
        speed_mps = float(action_clipped[1])

        return self._build_action_result(
            offset_km=offset_km,
            speed_mps=speed_mps,
            step=step,
            episode=episode,
            action_raw=action,
        )

    def _check_action(self, action: np.ndarray):
        if not isinstance(action, np.ndarray):
            raise ValueError("Action must be a numpy array.")
        if action.shape != (2,):
            raise ValueError(f"Action must be of shape (2,), got {action.shape}.")


def get_action_handler(action_space_config: ActionSpaceConfig) -> ActionHandler:
    """Factory function to get the appropriate action handler based on the type. Returns
    an instanciated action handler object.
    """
    type_key = action_space_config.action_space_type

    action_handler_map = {
        "discrete": DiscreteGCAH,
        "continuous": ContinuousGCAH,
    }

    if type_key not in action_handler_map:
        raise ValueError(f"Unknown action handler type: {type_key}")
    return action_handler_map[type_key](action_space_config)
