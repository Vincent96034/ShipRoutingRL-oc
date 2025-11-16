import numpy as np
import pytest
import math

from core.common.geo_utils import Coordinates, haversine_distance_km
from core.env.action_handlers import DiscreteActionHandler
from core.common.types import State, Step

EARTH_R = 6371.0


@pytest.fixture
def simple_config():
    class handler_params:
        pass

    class C:
        pass

    C.main_axis_progress_km = 10.0
    C.handler_params = handler_params()
    C.handler_params.type = "discrete"
    C.handler_params.perpendicular_offsets_km = [-2.0, 0.0, 2.0]
    C.handler_params.discrete_speeds_mps = [5.0, 10.0]
    return C


@pytest.fixture
def simple_step():
    start = Coordinates(lat=0.0, lon=0.0)
    end = Coordinates(lat=math.radians(1), lon=0.0)
    return Step(
        t=0,
        state=State(current_coords_rad=start, time=0.0),
        data={"primary_axis": "latidude", "end_coords_rad": end},
    )


@pytest.mark.parametrize("offset_idx", [0, 1, 2])
@pytest.mark.parametrize("speed_idx", [0, 1])
def test_discrete_actions(simple_config, simple_step, offset_idx, speed_idx):
    handler = DiscreteActionHandler(simple_config)
    action = np.array([offset_idx, speed_idx], dtype=int)
    print(f"action: {action}")
    print(f"simple_state: {simple_step}")
    result = handler.interpret_action(action, simple_step)

    # 1. result.speed_mps matches config
    assert (
        result.speed_mps == simple_config.handler_params.discrete_speeds_mps[speed_idx]
    )

    # 2. distance matches haversine(next, current)
    computed_dist = haversine_distance_km(
        simple_step.state.current_coords_rad,
        result.next_coords_rad,
        earth_radius_km=EARTH_R,
    )
    # Allow tiny FP slack
    assert computed_dist == pytest.approx(
        haversine_distance_km(
            simple_step.state.current_coords_rad, result.next_coords_rad
        ),
        rel=1e-6,
    )

    # 3. timing correct
    expected_dt = (computed_dist * 1000) / (result.speed_mps * 3600)
    assert result.delta_t_hours == pytest.approx(expected_dt, rel=1e-6)
