# -- ship_physics.py ---
import math
import logging

import numpy as np
from typing import Protocol

from core.utils import setup_logging, log_timing
from core.common.geo_utils import haversine_distance_km, get_destination_point
from core.common.types import State, Step, Coordinates, Episode, PhysicsResult
from core.env.action_handlers import ActionHandler
from core.env_config import EnvConfig

setup_logging()
logger = logging.getLogger(__name__)
_dbg = logger.isEnabledFor(logging.DEBUG)


class EnvironmentInterface(Protocol):
    def load(self) -> None: ...
    def get(self, coords_deg: Coordinates, time: float) -> dict | list: ...


class FuelConsumptionModel(Protocol):
    def predict(self, features: dict) -> float: ...


class LandChecker(Protocol):
    def is_on_land(self, coords_deg: Coordinates) -> bool: ...


class ShipPhysics:
    def __init__(
        self,
        config: EnvConfig,
        action_handler: ActionHandler,
        env_if: EnvironmentInterface,
        fuel_model: FuelConsumptionModel,
        land_checker: LandChecker,
        use_batched: bool = False,
    ):
        self.config = config
        self.env_if = env_if
        self.fuel_model = fuel_model
        self.land_checker = land_checker
        self.action_handler = action_handler
        self.use_batched = use_batched
        self.env_if.load()

    @log_timing("ship_physics_propagate")
    def propagate(
        self,
        prior_step: Step,
        episode_info: Episode,
        action_vec: np.ndarray,
    ) -> PhysicsResult:
        """Propagate the physics of the ship based on the current state and action.

        Args:
            prior_step: The previous step in the environment
            action_vec: The action vector to execute
            episode_info: The current episode information

        Returns:
            PhysicsResult: The result of the physics propagation
        """
        prior_state = prior_step.state

        # Interpret the action
        action_result = self.action_handler.interpret_action(
            action=action_vec,
            step=prior_step,
            episode=episode_info,
        )

        next_coords_rad = action_result.next_coords_rad
        speed_mps = action_result.speed_mps
        heading_deg = action_result.heading_deg
        delta_t_hours = action_result.delta_t_hours
        segment_distance_km = action_result.segment_distance_km

        # Create the new state
        new_state = State(
            time=prior_state.time + delta_t_hours * 3600,
            current_coords_rad=next_coords_rad,
        )

        # Check if we're on land
        is_on_land = self.land_checker.is_on_land(coords_deg=next_coords_rad.to_deg())

        # If we're on land, we don't need to calculate fuel consumption
        fuel_consumed_kg = 0.0
        if not is_on_land:
            fuel_consumed_kg = self._calculate_fuel_consumption_along_path(
                start_coords_rad=prior_state.current_coords_rad,
                start_time=prior_state.time,
                speed_mps=speed_mps,
                heading_deg=heading_deg,
                delta_t_hours=delta_t_hours,
            )

        # Check if we reached the destination
        dist_to_dest_km = haversine_distance_km(
            new_state.current_coords_rad, episode_info.end_coords_rad
        )
        is_at_destination = (
            dist_to_dest_km <= self.config.state.destination_threshold_km
        )

        # Check if we're overdue
        overdue_hours = float(new_state.time - episode_info.deadline_soft_time) / 3600.0
        if overdue_hours <= 0:
            overdue_hours = 0.0  # Only report positive values if overdue

        return PhysicsResult(
            new_state=new_state,
            action_result=action_result,
            is_on_land=is_on_land,
            fuel_consumed_kg=fuel_consumed_kg,
            distance_travelled_km=segment_distance_km,
            delta_t_hours=delta_t_hours,
            is_at_destination=is_at_destination,
            overdue_hours=overdue_hours,
            exec_info={},
        )

    def _calculate_fuel_consumption_along_path(
        self,
        start_coords_rad: Coordinates,
        start_time: float,
        speed_mps: float,
        heading_deg: float,
        delta_t_hours: float,
        **kwargs,
    ) -> float:
        """Router to the appropriate fuel consumption calculation method based on
        whether batched calculations are enabled."""
        if self.use_batched:
            return self._batch_calculate_fuel_consumption_along_path(
                start_coords_rad=start_coords_rad,
                start_time=start_time,
                speed_mps=speed_mps,
                heading_deg=heading_deg,
                delta_t_hours=delta_t_hours,
                **kwargs,
            )
        else:
            return self._single_calculate_fuel_consumption_along_path(
                start_coords_rad=start_coords_rad,
                start_time=start_time,
                speed_mps=speed_mps,
                heading_deg=heading_deg,
                delta_t_hours=delta_t_hours,
                **kwargs,
            )

    @log_timing("_fuel_consumption_calculation")
    def _single_calculate_fuel_consumption_along_path(
        self,
        start_coords_rad: Coordinates,
        start_time: float,
        speed_mps: float,
        heading_deg: float,
        delta_t_hours: float,
        **kwargs,
    ) -> float:
        """Calculates the estimated fuel consumption for a ship traveling along a defined
        path segment. The path is defined by a starting point, a constant speed and
        heading, and a duration. Weather conditions are queried at sub-intervals along
        this path. start_time is an absolute Unix timestamp in seconds.

        Args:
            start_coords_rad (Coordinates): Starting pos of this specific travel leg (rad)
            start_time (float): Absolute Unix timestamp at the start of this leg
            speed_mps (float): Constant speed for this leg (m/s)
            heading_deg (float): Constant global heading for this leg (degrees)
            delta_t_hours (float): Total duration of this travel leg (hours)

        Returns:
            float: Estimated fuel consumption for this leg (kg)
        """
        if _dbg:
            logger.debug(
                f"Calculating fuel consumption along path: start_coords_rad={start_coords_rad}, "
                f"start_time={start_time}, speed_mps={speed_mps}, heading_deg={heading_deg}, "
                f"delta_t_hours={delta_t_hours}"
            )
            logger.debug("Starting Integration loop ...")

        if delta_t_hours <= 1e-6:  # Epsilon for floating point comparison
            return 0.0

        total_fuel_consumed_kg = 0.0
        cumulative_time_elapsed_hours = 0.0  # Time elapsed within this segment in hours
        integration_dt_hours = self.config.state.integration_dt_hours

        segment_heading_rad = math.radians(heading_deg)  # todo: check if fits model
        current_leg_start_coords_rad = start_coords_rad.to_rad()

        iteration = 0
        while cumulative_time_elapsed_hours < delta_t_hours - 1e-6:
            # 1) Determine the duration of the current sub-segment
            time_remaining_on_segment_hours = (
                delta_t_hours - cumulative_time_elapsed_hours
            )
            current_sub_segment_duration_hours = min(
                integration_dt_hours, time_remaining_on_segment_hours
            )
            if current_sub_segment_duration_hours <= 1e-6:
                break

            # 2) Find the midpoint in time and space
            time_midpoint_offset_hours = cumulative_time_elapsed_hours + (
                current_sub_segment_duration_hours / 2.0
            )
            distance_to_midpoint_km = (
                speed_mps * (time_midpoint_offset_hours * 3600.0)
            ) / 1000.0
            midpoint_coords_rad = get_destination_point(
                coords_rad=current_leg_start_coords_rad,
                bearing_rad=segment_heading_rad,
                distance_km=distance_to_midpoint_km,
            )

            # 3) Turn that midpoint offset into a real timestamp for the weather API
            offset_from_leg_start_seconds = time_midpoint_offset_hours * 3600.0
            weather_query_time_seconds = start_time + offset_from_leg_start_seconds

            weather_conditions = self.env_if.get(
                coords_deg=midpoint_coords_rad.to_deg(),
                time=weather_query_time_seconds,
            )
            if not isinstance(weather_conditions, dict):
                logger.warning(
                    "Weather data not available or invalid at %s, time %s. "
                    "Proceeding without weather effects for this sub-step.",
                    midpoint_coords_rad.to_deg(),
                    weather_query_time_seconds,
                )
                weather_conditions = {}

            # 4) Compute fuel consumption for this sub-segment
            fuel_features = {
                "speed_ms": speed_mps,
                "heading_deg": heading_deg,
                **weather_conditions,
                **kwargs,
            }
            fuel_rate_kg_per_hour = self.fuel_model.predict(fuel_features)
            fuel_this_sub_step_kg = (
                fuel_rate_kg_per_hour * current_sub_segment_duration_hours
            )

            total_fuel_consumed_kg += fuel_this_sub_step_kg
            cumulative_time_elapsed_hours += current_sub_segment_duration_hours

            iteration += 1

            if _dbg:
                logger.debug(
                    (
                        "=== Iteration %d ===\n"
                        "  [Sub-segment duration: %.6f hours]\n"
                        "  [Midpoint offset: %.6f hours]\n"
                        "  [Distance to midpoint: %.6f km]\n"
                        "  [Offset from leg start: %.2f s]\n"
                        "  [Weather query time: %s s]\n"
                        "  [Weather conditions: %r]\n"
                        "  [Fuel consumed this sub-segment: %.6f kg]\n"
                        "  [Total fuel consumed so far: %.6f kg]\n"
                        "  [Cumulative time elapsed: %.6f hours]",
                        iteration - 1,
                        current_sub_segment_duration_hours,
                        time_midpoint_offset_hours,
                        distance_to_midpoint_km,
                        offset_from_leg_start_seconds,
                        weather_query_time_seconds,
                        weather_conditions,
                        fuel_this_sub_step_kg,
                        total_fuel_consumed_kg,
                        cumulative_time_elapsed_hours,
                    )
                )

        return total_fuel_consumed_kg

    @log_timing("_fuel_consumption_calculation_batched")
    def _batch_calculate_fuel_consumption_along_path(
        self,
        start_coords_rad: Coordinates,
        start_time: float,
        speed_mps: float,
        heading_deg: float,
        delta_t_hours: float,
        **kwargs,
    ) -> float:
        if delta_t_hours <= 1e-6:
            return 0.0

        # 1) locals for speed
        dt = self.config.state.integration_dt_hours
        env_if = self.env_if
        fuel_model = self.fuel_model
        seg_rad = math.radians(heading_deg)

        # 2) compute number of sub-segments
        n_steps = int(math.ceil(delta_t_hours / dt))

        # 3) build lists of midpoints, durations
        mid_coords: list[Coordinates] = []
        query_times: list[float] = []
        durations: list[float] = []

        for i in range(n_steps):
            # duration of this sub-segment
            dur = dt if i < n_steps - 1 else delta_t_hours - dt * (n_steps - 1)
            # time offset to midpoint (hours)
            mid_off_h = (i + 0.5) * dt
            # distance to midpoint (km)
            dist_mid_km = speed_mps * (mid_off_h * 3600.0) / 1000.0

            # compute midpoint coords in radians
            mid_rad = get_destination_point(
                coords_rad=start_coords_rad,
                bearing_rad=seg_rad,
                distance_km=dist_mid_km,
            )
            # convert once to degrees tuple
            mid_coords.append(mid_rad.to_deg())
            query_times.append(start_time + mid_off_h * 3600.0)
            durations.append(dur)

        if _dbg:
            logger.debug("Midpoint coordinates: %s", mid_coords)
            logger.debug("Query times: %s", query_times)
            logger.debug("Durations: %s", durations)

        # 4) batch-query weather: returns List[dict]
        weather_batch = env_if.get_batch(
            coords_deg_list=mid_coords,
            time_list=query_times,
        )
        # ensure we have the same length
        assert len(weather_batch) == len(durations)

        # 5) build feature dicts for batch fuel prediction
        features_batch = []
        for wx in weather_batch:
            # if service returned None or invalid
            if not isinstance(wx, dict):
                wx = {}
            feat = {
                "speed_ms": speed_mps,
                "heading_deg": heading_deg,
                **wx,
                **kwargs,
            }
            features_batch.append(feat)

        # 6) batch predict rates (kg/hour)
        rates = fuel_model.predict_batch(features_batch)

        if _dbg:
            logger.debug("Features batch for fuel model: %s", features_batch)
            logger.debug("Predicted fuel rates (kg/hour): %s", rates)

        # 7) accumulate total fuel
        total_fuel = 0.0
        for rate, dur in zip(rates, durations):
            total_fuel += rate * dur

        if _dbg:
            logger.debug("Total fuel consumption: %.6f kg", total_fuel)

        return total_fuel
