import math
import pytest
from core.common.geo_utils import (
    Coordinates,
    get_destination_point,
    haversine_distance_km,
    get_bearing,
)

EARTH_R = 6371.0


def test_destination_due_east_equator():
    start = Coordinates(lat=0.0, lon=0.0)
    # 1° of longitude at equator ≈ 111.195 km
    dest = get_destination_point(
        start, math.radians(90), 111.195, earth_radius_km=EARTH_R
    )
    assert pytest.approx(math.radians(0), abs=1e-6) == dest.lat
    assert pytest.approx(math.radians(1), abs=1e-6) == dest.lon


def test_destination_due_north_meridian():
    start = Coordinates(lat=0.0, lon=0.0)
    # 1° of latitude ≈ 111.195 km
    dest = get_destination_point(start, 0.0, 111.195, earth_radius_km=EARTH_R)
    assert pytest.approx(math.radians(1), abs=1e-6) == dest.lat
    assert pytest.approx(0.0, abs=1e-6) == dest.lon


def test_destination_zero_distance():
    start = Coordinates(lat=math.radians(10), lon=math.radians(-20))
    dest = get_destination_point(start, 1.2345, 0.0)
    assert dest.lat == pytest.approx(start.lat)
    assert dest.lon == pytest.approx(start.lon)


def test_haversine_zero():
    p = Coordinates(lat=0.1, lon=0.2)
    assert haversine_distance_km(p, p, earth_radius_km=EARTH_R) == pytest.approx(0.0)


def test_haversine_known():
    # between (0,0) and (0,1°E): ~111.195 km
    p1 = Coordinates(lat=0.0, lon=0.0)
    p2 = Coordinates(lat=0.0, lon=math.radians(1))
    d = haversine_distance_km(p1, p2, earth_radius_km=EARTH_R)
    assert d == pytest.approx(111.195, rel=1e-3)


def test_bearing_due_east():
    p1 = Coordinates(lat=0.0, lon=0.0)
    p2 = Coordinates(lat=0.0, lon=math.radians(1))
    # initial bearing due east == 90°
    b = get_bearing(p1, p2, normalize=True)
    assert b == pytest.approx(math.radians(90), abs=1e-6)


def test_bearing_northeast_45deg():
    # from (0,0) to (1°N,1°E) should be ~45°
    p1 = Coordinates(0.0, 0.0)
    p2 = Coordinates(math.radians(1), math.radians(1))
    b = get_bearing(p1, p2, normalize=True)
    assert b == pytest.approx(math.radians(45), rel=1e-2)
