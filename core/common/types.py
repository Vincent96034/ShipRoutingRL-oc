# -- rl.types.py --
import math
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, TypedDict
import numpy as np

from core.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


@dataclass
class Coordinates:
    lat: float
    lon: float
    unit: str

    def to_deg(self) -> "Coordinates":
        if self.unit is None:
            logger.warning("Coordinates unit is not set. Assuming degrees.")
            return self
        if self.unit == "deg":
            return self
        return Coordinates(
            lat=math.degrees(self.lat), lon=math.degrees(self.lon), unit="deg"
        )

    def to_rad(self) -> "Coordinates":
        if self.unit is None:
            logger.warning("Coordinates unit is not set. Assuming radians.")
            return self
        if self.unit == "rad":
            return self
        return Coordinates(
            lat=math.radians(self.lat), lon=math.radians(self.lon), unit="rad"
        )


@dataclass
class ActionResult:
    action: np.ndarray
    next_coords_rad: Coordinates
    speed_mps: float
    heading_deg: float
    delta_t_hours: float
    segment_distance_km: float
    action_details: Dict[str, Any]


@dataclass
class State:
    time: float
    current_coords_rad: Coordinates


@dataclass
class RewardComponents:
    fuel: float = 0.0
    time: float = 0.0
    step: float = 0.0
    overdue: float = 0.0
    destination: float = 0.0
    collision: float = 0.0

    def total(self) -> float:
        return (
            self.fuel
            + self.time
            + self.step
            + self.overdue
            + self.destination
            + self.collision
        )

    def to_dict(self) -> Dict[str, float]:
        """Convert the reward components to a dictionary."""
        return {
            "fuel": self.fuel,
            "time": self.time,
            "step": self.step,
            "overdue": self.overdue,
            "destination": self.destination,
            "collision": self.collision,
        }

    def __add__(self, other: "RewardComponents") -> "RewardComponents":
        if not isinstance(other, RewardComponents):
            return NotImplemented
        return RewardComponents(
            fuel=self.fuel + other.fuel,
            time=self.time + other.time,
            step=self.step + other.step,
            overdue=self.overdue + other.overdue,
            destination=self.destination + other.destination,
            collision=self.collision + other.collision,
        )


class ExecutionInfo(TypedDict, total=False):
    """Runtime statistics for the environment."""

    action_interpretation_ms: float
    fuel_model_ms: float


@dataclass
class Step:
    """A step in the environment at time t.
    Contains the state of the environment at time t, the action taken at time t, and the
    reward received (t+1) for that action.
    """

    t: int
    state: State
    action: ActionResult
    terminated: Optional[bool] = None
    truncated: Optional[bool] = None
    reward: float = 0.0

    fuel_consumed: float = 0.0
    time_taken: float = 0.0
    distance_travelled: float = 0.0

    reward_components: RewardComponents = field(default_factory=RewardComponents)
    exec_info: Optional[ExecutionInfo] = None


@dataclass
class Episode:
    step_count: int = 0

    # state
    start_coords_rad: Coordinates = field(default_factory=Coordinates)
    end_coords_rad: Coordinates = field(default_factory=Coordinates)
    start_time: float = 0.0
    deadline_soft_time: float = 0.0
    deadline_hard_time: float = 0.0

    # totals
    distance_total: float = 0.0
    time_total: float = 0.0
    fuel_total: float = 0.0
    reward_total: float = 0.0
    reward_components_total: RewardComponents = field(default_factory=RewardComponents)
    speed_sum: float = 0.0  # to compute average speed


@dataclass
class PhysicsResult:
    """Results of the physics propagation before reward calculation."""

    new_state: State
    action_result: ActionResult
    is_on_land: bool
    fuel_consumed_kg: float
    distance_travelled_km: float
    delta_t_hours: float
    is_at_destination: bool
    overdue_hours: float
    exec_info: dict = field(default_factory=dict)
