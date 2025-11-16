# tests/test_ship_route_env.py (or your preferred test file location)

import pytest
import math
from unittest.mock import MagicMock


from core.env.environment import ShipRouteEnv
from core.common.types import Coordinates
from core.common.geo_utils import get_destination_point
from core.env_config import EnvConfig


@pytest.fixture
def mock_env_config():
    """Provides a mock configuration object."""
    # Use the actual EnvConfig if available and simple to instantiate,
    # otherwise, a MagicMock or a simplified mock class.
    config = EnvConfig()  # Or MagicMock(spec=EnvConfig) if EnvConfig is complex
    # If integration_dt_hours is read from config by the method:
    # config.simulation_params = {'fuel_integration_dt_hours': 10.0 / 60.0}
    return config


@pytest.fixture
def mock_env_interface():
    """Provides a mock environment interface."""
    return MagicMock()


@pytest.fixture
def mock_fuel_model():
    """Provides a mock fuel model."""
    return MagicMock()


@pytest.fixture
def ship_env_instance(mock_env_config, mock_env_interface, mock_fuel_model):
    """Creates an instance of ShipRouteEnv with mocked dependencies."""

    class LandChecker:
        def is_on_land(self, coords):
            return False

    return ShipRouteEnv(
        config=mock_env_config,
        environment_interface=mock_env_interface,
        fuel_model=mock_fuel_model,
        land_checker=LandChecker,
        # Add other necessary args for your actual constructor if any
    )


# Define some default parameters for tests
DEFAULT_START_LAT_DEG = 50.0
DEFAULT_START_LON_DEG = 0.0
DEFAULT_SPEED_MPS = 10.0  # 10 m/s = 36 km/h
DEFAULT_HEADING_DEG = 90.0  # Traveling East
DEFAULT_START_TIME_UNIX = 1715200000.0  # An arbitrary valid Unix timestamp (float)

# The integration_dt_hours is hardcoded to 10.0 / 60.0 in the method under test
SUT_INTEGRATION_DT_HOURS = 10.0 / 60.0

# Test cases for basic scenarios
basic_test_cases = [
    pytest.param(0.0, {"fixed_weather": {"temp": 15}}, 100.0, 0.0, id="zero_duration"),
    pytest.param(
        5.0 / 60.0,
        {"fixed_weather": {"temp": 15}},
        100.0,
        100.0 * (5.0 / 60.0),
        id="short_duration_single_sub_step",
    ),  # delta_t < integration_dt
    pytest.param(
        SUT_INTEGRATION_DT_HOURS,
        {"fixed_weather": {"temp": 15}},
        100.0,
        100.0 * SUT_INTEGRATION_DT_HOURS,
        id="one_full_sub_step",
    ),
    pytest.param(
        2.0 * SUT_INTEGRATION_DT_HOURS,
        {"fixed_weather": {"temp": 15}},
        100.0,
        100.0 * (2.0 * SUT_INTEGRATION_DT_HOURS),
        id="multiple_full_sub_steps",
    ),
    pytest.param(
        2.5 * SUT_INTEGRATION_DT_HOURS,
        {"fixed_weather": {"temp": 15}},
        100.0,
        100.0 * (2.5 * SUT_INTEGRATION_DT_HOURS),
        id="multiple_and_partial_sub_steps",
    ),
    pytest.param(
        SUT_INTEGRATION_DT_HOURS,
        {"empty_weather": {}},
        50.0,
        50.0 * SUT_INTEGRATION_DT_HOURS,
        id="no_weather_data_returns_empty_dict",
    ),
]


@pytest.mark.parametrize(
    "delta_t_hours, weather_setup, fuel_rate_setup, expected_fuel", basic_test_cases
)
def test_fuel_calculation_basic_scenarios(
    ship_env_instance,
    mock_env_interface,
    mock_fuel_model,
    delta_t_hours,
    weather_setup,
    fuel_rate_setup,
    expected_fuel,
):
    start_coords = Coordinates(
        DEFAULT_START_LAT_DEG, DEFAULT_START_LON_DEG, unit="deg"
    ).to_rad()

    if "fixed_weather" in weather_setup:
        mock_env_interface.get.return_value = weather_setup["fixed_weather"]
    elif "empty_weather" in weather_setup:
        mock_env_interface.get.return_value = {}  # Simulate interface returning empty dict

    mock_fuel_model.predict.return_value = fuel_rate_setup

    actual_fuel = ship_env_instance._calculate_fuel_consumption_along_path(
        start_coords_rad=start_coords,
        start_time=DEFAULT_START_TIME_UNIX,
        speed_mps=DEFAULT_SPEED_MPS,
        heading_deg=DEFAULT_HEADING_DEG,
        delta_t_hours=delta_t_hours,
    )

    assert actual_fuel == pytest.approx(expected_fuel)

    num_expected_calls = (
        math.ceil(delta_t_hours / SUT_INTEGRATION_DT_HOURS)
        if delta_t_hours > 1e-6
        else 0
    )
    if (
        delta_t_hours > 1e-6
        and abs(delta_t_hours % SUT_INTEGRATION_DT_HOURS) < 1e-6
        and num_expected_calls > 0
    ):  # Exact multiple ending exactly on boundary
        pass  # num_expected_calls is correct
    elif (
        delta_t_hours > 1e-6 and delta_t_hours < SUT_INTEGRATION_DT_HOURS
    ):  # single partial step
        num_expected_calls = 1

    if delta_t_hours > 1e-6:
        assert mock_env_interface.get.call_count == num_expected_calls
        assert mock_fuel_model.predict.call_count == num_expected_calls
        # Example of checking call arguments for the first call if it happened
        if num_expected_calls > 0:
            first_call_args = mock_fuel_model.predict.call_args_list[0][0][
                0
            ]  # features dict
            assert first_call_args["speed_mps"] == DEFAULT_SPEED_MPS
            assert first_call_args["heading_deg"] == DEFAULT_HEADING_DEG
            if "fixed_weather" in weather_setup:
                assert first_call_args["temp"] == weather_setup["fixed_weather"]["temp"]
    else:
        mock_env_interface.get.assert_not_called()
        mock_fuel_model.predict.assert_not_called()


def test_fuel_calculation_changing_weather_temporal(
    ship_env_instance, mock_env_interface, mock_fuel_model
):
    start_coords = Coordinates(
        DEFAULT_START_LAT_DEG, DEFAULT_START_LON_DEG, unit="deg"
    ).to_rad()
    start_time_unix = DEFAULT_START_TIME_UNIX
    # 30 minutes total, 3 integration steps of 10 mins each.
    # Midpoints of sub-segments (relative to leg start): 5 min, 15 min, 25 min.
    delta_t_hours = 30.0 / 60.0

    # Weather changes after 12.5 minutes from the start_time_unix for the leg
    time_boundary_offset_from_leg_start_sec = (12.5 / 60.0) * 3600.0  # 12.5 minutes

    weather_A_conditions = {"weather_source": "A", "wind_speed": 5}  # Before boundary
    weather_B_conditions = {"weather_source": "B", "wind_speed": 10}  # After boundary
    fuel_rate_A = 100.0
    fuel_rate_B = 150.0

    def weather_side_effect(coords_deg, time):
        # time_unix_sec is the absolute time for the query
        if time < start_time_unix + time_boundary_offset_from_leg_start_sec:
            return weather_A_conditions
        else:
            return weather_B_conditions

    mock_env_interface.get.side_effect = weather_side_effect

    def fuel_side_effect(features):
        if features.get("weather_source") == "A":
            return fuel_rate_A
        if features.get("weather_source") == "B":
            return fuel_rate_B
        pytest.fail(
            "Fuel model called with unexpected weather features"
        )  # Should not happen
        return 0

    mock_fuel_model.predict.side_effect = fuel_side_effect

    actual_fuel = ship_env_instance._calculate_fuel_consumption_along_path(
        start_coords_rad=start_coords,
        start_time=start_time_unix,
        speed_mps=DEFAULT_SPEED_MPS,
        heading_deg=DEFAULT_HEADING_DEG,
        delta_t_hours=delta_t_hours,
    )

    # Step 1 (midpoint at 5 min): time offset < 12.5 min => Weather A, Rate A
    # Step 2 (midpoint at 15 min): time offset > 12.5 min => Weather B, Rate B
    # Step 3 (midpoint at 25 min): time offset > 12.5 min => Weather B, Rate B
    expected_fuel = (
        (fuel_rate_A * SUT_INTEGRATION_DT_HOURS)
        + (fuel_rate_B * SUT_INTEGRATION_DT_HOURS)
        + (fuel_rate_B * SUT_INTEGRATION_DT_HOURS)
    )
    assert actual_fuel == pytest.approx(expected_fuel)
    assert mock_env_interface.get.call_count == 3
    assert mock_fuel_model.predict.call_count == 3


def test_fuel_calculation_changing_weather_spatial(
    ship_env_instance, mock_env_interface, mock_fuel_model, mock_env_config
):
    start_coords_rad = Coordinates(
        DEFAULT_START_LAT_DEG, DEFAULT_START_LON_DEG, unit="deg"
    ).to_rad()
    # 20 minutes total = 2 integration steps. Midpoints at 5 min and 15 min into the segment.
    delta_t_hours = 20.0 / 60.0
    speed_mps = DEFAULT_SPEED_MPS  # 10 m/s = 36 km/h
    heading_deg = DEFAULT_HEADING_DEG  # East

    # Calculate positions for logic:
    # Midpoint of 1st sub-segment (after 5 min = 300s). Dist = 10m/s * 300s = 3km
    pos_mid_1st_sub_rad = get_destination_point(
        start_coords_rad,
        math.radians(heading_deg),
        3.0,
    )
    # Midpoint of 2nd sub-segment (after 15 min = 900s). Dist = 10m/s * 900s = 9km
    pos_mid_2nd_sub_rad = get_destination_point(  # noqa
        start_coords_rad,
        math.radians(heading_deg),
        9.0,
    )

    # Define a spatial boundary (longitude in degrees) that falls between the two midpoints
    # The midpoints will be slightly different due to Earth's curvature if not exactly on equator heading East/West
    # Let's use the longitude of the first midpoint and add a small offset for the boundary.
    boundary_lon_deg = (
        pos_mid_1st_sub_rad.to_deg().lon + 0.0001
    )  # Small offset to ensure first is before

    weather_X_conditions = {"region": "X", "current_speed": 0.5}  # Before boundary
    weather_Y_conditions = {"region": "Y", "current_speed": 1.5}  # After boundary
    fuel_rate_X = 120.0
    fuel_rate_Y = 170.0

    # Keep track of calls to verify coordinates
    weather_calls_args = []

    def weather_side_effect_spatial(coords_deg: Coordinates, time):
        weather_calls_args.append({"coords_deg": coords_deg, "time": time})
        if coords_deg.lon < boundary_lon_deg:
            return weather_X_conditions
        else:
            return weather_Y_conditions

    mock_env_interface.get.side_effect = weather_side_effect_spatial

    def fuel_side_effect_spatial(features):
        if features.get("region") == "X":
            return fuel_rate_X
        if features.get("region") == "Y":
            return fuel_rate_Y
        pytest.fail("Fuel model called with unexpected region features")
        return 0

    mock_fuel_model.predict.side_effect = fuel_side_effect_spatial

    actual_fuel = ship_env_instance._calculate_fuel_consumption_along_path(
        start_coords_rad=start_coords_rad,
        start_time=DEFAULT_START_TIME_UNIX,
        speed_mps=speed_mps,
        heading_deg=heading_deg,
        delta_t_hours=delta_t_hours,
    )

    # Midpoint of 1st sub-segment should get Weather X.
    # Midpoint of 2nd sub-segment should get Weather Y.
    expected_fuel = (fuel_rate_X * SUT_INTEGRATION_DT_HOURS) + (
        fuel_rate_Y * SUT_INTEGRATION_DT_HOURS
    )
    assert actual_fuel == pytest.approx(expected_fuel)
    assert mock_env_interface.get.call_count == 2
    assert mock_fuel_model.predict.call_count == 2

    # Verify coordinates passed to weather interface
    assert len(weather_calls_args) == 2
    assert (
        weather_calls_args[0]["coords_deg"].lon < boundary_lon_deg
    )  # First call, should be Weather X
    assert (
        weather_calls_args[1]["coords_deg"].lon >= boundary_lon_deg
    )  # Second call, should be Weather Y
