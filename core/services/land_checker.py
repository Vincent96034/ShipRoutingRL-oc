import logging
from global_land_mask import globe

from core.common.types import Coordinates
from core.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


class GlobalLandMaskChecker:
    def is_on_land(self, coords_deg: Coordinates) -> bool:
        """Checks if the given coordinates are on land using the global_land_mask.
        Expects Coordinates object with lat/lon in degrees.
        """
        if coords_deg.unit != "deg":
            logger.warning(
                f"Received coordinates with unit '{coords_deg.unit}'. Converting to "
                "degrees for land check."
            )
            coords_deg = coords_deg.to_deg()

        # on_land is of type np.False_
        on_land = globe.is_land(lat=coords_deg.lat, lon=coords_deg.lon)
        # Convert to boolean
        on_land = bool(on_land)
        logger.debug(f"Land check for {coords_deg}: {on_land}")
        return on_land
