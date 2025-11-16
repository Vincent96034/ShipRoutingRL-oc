# --- geo_utils.py ---
import math
import logging

from core.utils import setup_logging, log_timing
from core.common.types import Coordinates

setup_logging()
logger = logging.getLogger(__name__)


@log_timing("get_bearing")
def get_bearing(
    coords1: Coordinates, coords2: Coordinates, normalize: bool = True
) -> float:
    """Calculates the initial bearing (forward azimuth) from coord1 to coord2 on a sphere.

    All angles in radians.
    Returns bearing in radians.
    """
    for c in (coords1, coords2):
        assert -math.pi / 2 <= c.lat <= math.pi / 2, (
            "Latitude out of range (–π/2 … +π/2)"
        )
        assert -math.pi <= c.lon <= math.pi, "Longitude out of range (–π … +π)"

    delta_lon = coords2.lon - coords1.lon
    x = math.cos(coords2.lat) * math.sin(delta_lon)
    y = math.cos(coords1.lat) * math.sin(coords2.lat) - math.sin(
        coords1.lat
    ) * math.cos(coords2.lat) * math.cos(delta_lon)
    bearing = math.atan2(x, y)
    if normalize:
        bearing = (bearing + 2 * math.pi) % (2 * math.pi)
    return bearing


@log_timing("get_destination_point")
def get_destination_point(
    coords_rad: Coordinates,
    bearing_rad: float,
    distance_km: float,
    earth_radius_km=6371.0,
    normalize_lon=True,
) -> Coordinates:
    """Calculates the destination point given a starting point, bearing, and distance,
    using the spherical-earth forward-geodesic formula.

    All angles in radians, distance in kilometers.
    Returns (lat_dest_rad, lon_dest_rad) in radians.
    """

    # --- 1. input validation ---
    assert -math.pi / 2 <= coords_rad.lat <= math.pi / 2, (
        "lat_rad out of range (–π/2 … +π/2)"
    )
    assert -math.pi <= coords_rad.lon <= math.pi, "lon_rad out of range (–π … +π)"
    # normalize bearing into [0, 2π)
    bearing_rad = bearing_rad % (2 * math.pi)
    assert 0 <= bearing_rad < 2 * math.pi, "bearing_rad out of range (0 … 2π)"
    assert distance_km >= 0, "distance_km must be non-negative"
    assert earth_radius_km > 0, "earth_radius_km must be positive"

    # --- 2. core spherical-trigonometry ---
    angular_distance = distance_km / earth_radius_km  # central angle

    sin_phi1 = math.sin(coords_rad.lat)
    cos_phi1 = math.cos(coords_rad.lat)
    sin_delta = math.sin(angular_distance)
    cos_delta = math.cos(angular_distance)

    # latitude of destination
    x = sin_phi1 * cos_delta + cos_phi1 * sin_delta * math.cos(bearing_rad)
    # clamp to [-1, +1] to guard against floating-point error
    x = max(-1.0, min(1.0, x))
    lat_dest_rad = math.asin(x)

    # longitude difference
    y = math.sin(bearing_rad) * sin_delta * cos_phi1
    z = cos_delta - sin_phi1 * math.sin(lat_dest_rad)
    lon_diff = math.atan2(y, z)

    lon_dest_rad = coords_rad.lon + lon_diff

    if normalize_lon:  # longitude normalization to [–π, +π)
        lon_dest_rad = (lon_dest_rad + math.pi) % (2 * math.pi) - math.pi

    return Coordinates(lat=lat_dest_rad, lon=lon_dest_rad, unit="rad")


@log_timing("haversine_distance_km")
def haversine_distance_km(
    coords1: Coordinates,
    coords2: Coordinates,
    earth_radius_km: float = 6371.0,
) -> float:
    """Great-circle distance between two points on a sphere using the Haversine formula.

    All angles in radians.
    Returns distance in kilometres, distance in kilometers.
    """
    for c in (coords1, coords2):
        assert isinstance(c, Coordinates), "coords1 and coords2 must be Coordinates"
        assert isinstance(c.lat, float), f"lat must be a float. Got {type(c.lat)}"
        assert isinstance(c.lon, float), f"lon must be a float. Got {type(c.lon)}"
        assert -math.pi / 2 <= c.lat <= math.pi / 2, (
            "latitude out of range (–π/2 … +π/2)"
        )
        assert -math.pi <= c.lon <= math.pi, "longitude out of range (–π … +π)"
    assert earth_radius_km > 0, "earth_radius_km must be positive"

    dlat = coords2.lat - coords1.lat
    dlon = coords2.lon - coords1.lon
    sin_dlat_2 = math.sin(dlat / 2.0)
    sin_dlon_2 = math.sin(dlon / 2.0)

    a = (
        sin_dlat_2 * sin_dlat_2
        + math.cos(coords1.lat) * math.cos(coords2.lat) * sin_dlon_2 * sin_dlon_2
    )
    # Clamp a to [0, 1] to protect against tiny numeric overshoot
    a = min(1.0, max(0.0, a))
    # Use asin for clarity (atan2 is also fine)
    c_angle = 2.0 * math.asin(math.sqrt(a))
    return earth_radius_km * c_angle
