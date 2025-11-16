import logging
from functools import lru_cache
from typing import Dict, Any, Optional, List

# import xgboost as xgb
import numpy as np
import pandas as pd
import xarray as xr

from core.common.types import Coordinates
from core.utils import setup_logging, log_timing
from core.gcs_io import load_xrds

setup_logging()
logger = logging.getLogger(__name__)

LRU_CACHE_MAXSIZE = 4608


class WeatherQuerier:
    def __init__(
        self,
        data_version: str = "latest",
        load_into_memory: bool = True,
        waves_dataset_path: Optional[str] = None,
        currents_dataset_path: Optional[str] = None,
        weather_dataset_path: Optional[str] = None,
    ):
        """Initializes the WeatherQuerier by loading pre-processed NetCDF data.

        Args:
            data_version: Version of the dataset to load. Default: "latest".
            load_into_memory: If True, loads entire datasets into RAM.
        """
        self.data_version = data_version
        self.load_into_memory = load_into_memory
        self._loaded = False

        self.ds_waves: Optional[xr.Dataset] = None
        self.ds_currents: Optional[xr.Dataset] = None
        self.ds_weather: Optional[xr.Dataset] = None

        # Standardized coordinate names expected in pre-processed files
        self.lat_coord_name = "latitude"
        self.lon_coord_name = "longitude"
        self.time_coord_name = "time"

        # Optional dataset paths for custom datasets
        self.waves_dataset_path = (
            waves_dataset_path or "weather-grid-clean-2024-12-01_15/ds_waves.nc"
        )
        self.currents_dataset_path = (
            currents_dataset_path or "weather-grid-clean-2024-12-01_15/ds_current.nc"
        )
        self.weather_dataset_path = (
            weather_dataset_path or "weather-grid-clean-2024-12-01_15/ds_weather.nc"
        )

    def load(self):
        logger.info("Loading WeatherQuerier datasets...")
        if self._loaded:
            return
        try:
            logger.info(f"Loading datasets (version={self.data_version}) ...")
            self.ds_waves = load_xrds(
                version=self.data_version,
                dataset=self.waves_dataset_path,
            )
            logger.debug("Loaded wave dataset.")

            self.ds_currents = load_xrds(
                version=self.data_version,
                dataset=self.currents_dataset_path,
            )
            logger.debug("Loaded current dataset.")

            self.ds_weather = load_xrds(
                version=self.data_version,
                dataset=self.weather_dataset_path,
            )
            logger.debug("Loaded weather dataset.")

            if self.load_into_memory:
                logger.info("Loading all datasets into memory...")
                if self.ds_waves:
                    self.ds_waves.load()
                if self.ds_currents:
                    self.ds_currents.load()
                if self.ds_weather:
                    self.ds_weather.load()
                logger.info("All datasets loaded into memory.")

            # Verify coordinate names (optional, good for sanity check)
            self._verify_coords(self.ds_waves, "waves")
            self._verify_coords(self.ds_currents, "currents")
            self._verify_coords(self.ds_weather, "weather")

            logger.info("WeatherQuerier initialized successfully.")
            self._loaded = True

        except Exception as e:
            logger.error(f"Failed to initialize WeatherQuerier: {e}", exc_info=True)
            self.ds_waves, self.ds_currents, self.ds_weather = None, None, None
            raise

    def _verify_coords(self, ds: Optional[xr.Dataset], ds_name: str):
        if ds is None:
            return
        for coord in [self.lat_coord_name, self.lon_coord_name, self.time_coord_name]:
            if coord not in ds.coords:
                logger.warning(
                    f"Coordinate '{coord}' not found in {ds_name} dataset. Available: {list(ds.coords.keys())}"
                )

    # Cached method to fetch data from a specific dataset
    # The cache key includes the dataset identifier to distinguish queries
    @lru_cache(maxsize=768)  # Total cache entries (e.g., 256 per dataset type)
    @log_timing("weather_fetch_specific_dataset")
    def _fetch_data_from_specific_dataset(
        self,
        dataset_id: str,  # 'waves', 'currents', or 'weather'
        query_lat_deg: float,
        query_lon_deg: float,
        query_time_np64: np.datetime64,
    ) -> Dict[str, Any]:
        """
        Internal cached method to fetch data from one specific dataset (waves, currents, or weather)
        for a given query point. Uses 'nearest' selection.
        """
        active_ds: Optional[xr.Dataset] = None
        if dataset_id == "waves":
            active_ds = self.ds_waves
        elif dataset_id == "currents":
            active_ds = self.ds_currents
        elif dataset_id == "weather":
            active_ds = self.ds_weather

        if active_ds is None:
            # This case should ideally be prevented by checks in the get() method
            logger.warning(
                f"Dataset '{dataset_id}' is not loaded. Returning empty dict."
            )
            return {}

        # logger.debug(f"Cache MISS for {dataset_id} at L/L/T: {query_lat_deg:.2f}/{query_lon_deg:.2f}/{query_time_np64}.")
        try:
            selection_dict = {
                self.lat_coord_name: query_lat_deg,
                self.lon_coord_name: query_lon_deg,
                self.time_coord_name: query_time_np64,
            }
            # Use nearest selection to find the closest point in the dataset
            data_point = active_ds.sel(selection_dict, method="nearest")

            # Extract all data variables into a dictionary.
            # Assumes variables are already correctly named and in correct units due to pre-processing.
            result_dict = {}
            for var_name in data_point.data_vars:
                try:
                    value = data_point[
                        var_name
                    ].item()  # .item() converts 0-dim array to scalar
                    if isinstance(value, (np.float32, np.float64)):
                        value = float(value)
                    elif isinstance(value, (np.int32, np.int64)):
                        value = int(value)
                    result_dict[str(var_name)] = value
                except ValueError:
                    logger.warning(
                        f"Var '{var_name}' in {dataset_id} not scalar after sel. Value: {data_point[var_name].values}. Skipping."
                    )
                except Exception as e_var:
                    logger.error(
                        f"Error processing var '{var_name}' in {dataset_id}: {e_var}"
                    )
            return result_dict

        except Exception as e:
            logger.error(
                f"Error querying dataset '{dataset_id}' for L/L/T: {query_lat_deg}/{query_lon_deg}/{query_time_np64}. Error: {e}",
                exc_info=False,
            )
            return {}

    @log_timing("weather_querier_get")
    def get(self, coords_deg: Coordinates, time: float) -> Dict[str, Any]:
        """Retrieves combined environment data from waves, currents, and weather datasets
        for the given coordinates (in degrees) and time (Unix timestamp in seconds).
        Handles different spatial granularities by querying each dataset independently.
        """
        if not self._loaded:
            logger.info("WeatherQuerier not loaded! Loading now ...")
            self.load()
            logger.info("WeatherQuerier loaded successfully.")

        if not all([self.ds_waves, self.ds_currents, self.ds_weather]):
            logger.error(
                "One or more datasets are not loaded in WeatherQuerier. Cannot get data."
            )
            return {}

        query_lat_deg = coords_deg.to_deg().lat
        query_lon_deg = coords_deg.to_deg().lon

        try:
            query_datetime_np64 = pd.to_datetime(
                time, unit="s", utc=False
            ).to_datetime64()
        except Exception as e:
            logger.error(f"Invalid time value for conversion: {time}. Error: {e}")
            return {}

        wave_data = self._fetch_data_from_specific_dataset(
            "waves", query_lat_deg, query_lon_deg, query_datetime_np64
        )
        current_data = self._fetch_data_from_specific_dataset(
            "currents", query_lat_deg, query_lon_deg, query_datetime_np64
        )
        weather_data = self._fetch_data_from_specific_dataset(
            "weather", query_lat_deg, query_lon_deg, query_datetime_np64
        )

        combined_data: Dict[str, Any] = {}
        combined_data.update(wave_data)
        combined_data.update(current_data)
        combined_data.update(weather_data)
        return combined_data

    def get_batch(self, **kwargs) -> List[Dict[str, Any]]:
        raise NotImplementedError(
            "Batch querying not implemented for WeatherQuerier. Use "
            "CopernicusWeatherQuerier instead."
        )


class CopernicusWeatherQuerier:
    def __init__(
        self,
        data_version: str = "1747853979",
        load_into_memory: bool = False,
        wave_dataset_path: Optional[str] = None,
        current_dataset_path: Optional[str] = None,
        wind_dataset_path: Optional[str] = None,
        era5_dataset_path: Optional[str] = None,
        base_path_prefix: str = "",
        small_batch_cutoff: int = 3,
        use_chunking: bool = True,
    ):
        """WeatherQuerier for Copernicus grid dataset.
        Due to larger size, data must be provided as a local path.
        """

        self.data_version = data_version
        self.load_into_memory = load_into_memory
        self._loaded = False
        self.lat_coord_name = "latitude"
        self.lon_coord_name = "longitude"
        self.time_coord_name = "time"
        self.small_batch_cutoff = small_batch_cutoff
        self.use_chunking = use_chunking

        _base_path = f"{base_path_prefix}local/cache/data_master_thesis/weather-grid-clean-2023-10_2023-12"
        self.wave_dataset_path = (
            wave_dataset_path or f"{_base_path}/wave_{self.data_version}.nc"
        )
        self.current_dataset_path = (
            current_dataset_path or f"{_base_path}/current_{self.data_version}.nc"
        )
        self.wind_dataset_path = (
            wind_dataset_path or f"{_base_path}/wind_{self.data_version}.nc"
        )
        self.era5_dataset_path = (
            era5_dataset_path or f"{_base_path}/era5_{self.data_version}.nc"
        )

        self.ds_wave: Optional[xr.Dataset] = None
        self.ds_current: Optional[xr.Dataset] = None
        self.ds_wind: Optional[xr.Dataset] = None
        self.ds_era5: Optional[xr.Dataset] = None

    @log_timing("copernicus_weather_querier_load")
    def load(self):
        logger.info("Loading WeatherQuerier datasets...")
        if self._loaded:
            return
        logger.info(f"Loading datasets (version={self.data_version}) ...")
        # Load datasets
        self.ds_waves = xr.open_dataset(
            self.wave_dataset_path,
            chunks={"latitude": 144, "longitude": 144, "time": 10}
            if self.use_chunking
            else None,
        )
        self.ds_currents = xr.open_dataset(
            self.current_dataset_path,
            chunks={"latitude": 60, "longitude": 36, "time": 10}
            if self.use_chunking
            else None,
        )
        self.ds_wind = xr.open_dataset(
            self.wind_dataset_path,
            chunks={"latitude": 32, "longitude": 32, "time": 10}
            if self.use_chunking
            else None,
        )
        self.ds_era5 = xr.open_dataset(
            self.era5_dataset_path,
            chunks={"latitude": 144, "longitude": 144, "time": 10}
            if self.use_chunking
            else None,
        )
        logger.info("Datasets loaded successfully.")

        if self.load_into_memory:
            logger.info("Loading all datasets into memory...")
            self.ds_waves.load()
            self.ds_currents.load()
            self.ds_wind.load()
            self.ds_era5.load()
            logger.info("All datasets loaded into memory.")

        self._verify_coords(self.ds_waves, "waves")
        self._verify_coords(self.ds_currents, "currents")
        self._verify_coords(self.ds_wind, "wind")
        self._verify_coords(self.ds_era5, "era5")

        logger.info("WeatherQuerier initialized successfully.")
        self._loaded = True

    def _verify_coords(self, ds: Optional[xr.Dataset], ds_name: str):
        if ds is None:
            return
        for coord in [self.lat_coord_name, self.lon_coord_name, self.time_coord_name]:
            if coord not in ds.coords:
                logger.warning(
                    f"Coordinate '{coord}' not found in {ds_name} dataset. Available: "
                    f"{list(ds.coords.keys())}"
                )

    @lru_cache(maxsize=LRU_CACHE_MAXSIZE)
    @log_timing("_copernicus_weather_fetch_specific_dataset")
    def _fetch_data_from_specific_dataset(
        self,
        dataset_key: str,
        query_lat_deg: float,
        query_lon_deg: float,
        query_time_np64: np.datetime64,
    ) -> Dict[str, Any]:
        dataset_map = {
            "waves": self.ds_waves,
            "currents": self.ds_currents,
            "wind": self.ds_wind,
            "era5": self.ds_era5,
        }
        dataset = dataset_map.get(dataset_key)
        if dataset is None:
            logger.warning(
                f"Dataset '{dataset_key}' is not loaded. Returning empty dict."
            )
            return {}

        try:
            selection_dict = {
                self.lat_coord_name: query_lat_deg,
                self.lon_coord_name: query_lon_deg,
                self.time_coord_name: query_time_np64,
            }

            data_point = dataset.sel(selection_dict, method="nearest")
            result_dict = {}

            for var_name in data_point.data_vars:
                da = data_point[var_name]
                try:
                    # Try fast path (works for numpy-backed arrays)
                    value = da.item()
                except (AttributeError, NotImplementedError):
                    # Dask-backed array: compute then extract
                    try:
                        value = da.compute().item()
                    except Exception as e_inner:
                        logger.error(
                            f"Error computing '{var_name}' in {dataset_key}: {e_inner}"
                        )
                        continue

                # Cast to native Python types
                if isinstance(value, (np.floating, np.float32, np.float64)):
                    value = float(value)
                elif isinstance(value, (np.integer, np.int32, np.int64)):
                    value = int(value)

                result_dict[var_name] = value

            return result_dict

        except Exception as e:
            logger.error(
                f"Error querying dataset '{dataset_key}' for L/L/T: {query_lat_deg}/"
                f"{query_lon_deg}/{query_time_np64}. Error: {e}",
                exc_info=False,
            )
            return {}

    def _get_single(self, coords_deg: Coordinates, time: float) -> Dict[str, Any]:
        """The original scalar logic, but *not* delegating to get_batch."""
        if not self._loaded:
            self.load()

        lat = coords_deg.to_deg().lat
        lon = coords_deg.to_deg().lon
        try:
            t64 = pd.to_datetime(time, unit="s", utc=False).to_datetime64()
        except Exception:
            return {}

        out = {}
        # call the cached fetcher directly for each dataset
        out.update(self._fetch_data_from_specific_dataset("waves", lat, lon, t64))
        out.update(self._fetch_data_from_specific_dataset("currents", lat, lon, t64))
        out.update(self._fetch_data_from_specific_dataset("wind", lat, lon, t64))
        out.update(self._fetch_data_from_specific_dataset("era5", lat, lon, t64))
        return out

    @log_timing("copernicus_weather_querier_get_batch")
    def get_batch(
        self,
        coords_deg_list: List[Coordinates],
        time_list: List[float],
    ) -> List[Dict[str, Any]]:
        """Vectorised version of `get`.

        Args:
        coords_deg_list : list[Coordinates] Ship positions (deg)
        time_list       : list[float] Unix epoch seconds, same length

        Returns: list[dict] one combined-weather dict per query, same order.
        """
        if not self._loaded:
            logger.info("WeatherQuerier lazy-loading datasets …")
            self.load()

        n = len(coords_deg_list)
        if n == 0:
            return []
        # For small n, fall back to cached scalar path (cheaper start-up)
        if n <= self.small_batch_cutoff:
            return [self._get_single(c, t) for c, t in zip(coords_deg_list, time_list)]

        # vectorized path
        lats = np.array([c.to_deg().lat for c in coords_deg_list], dtype=np.float32)
        lons = np.array([c.to_deg().lon for c in coords_deg_list], dtype=np.float32)
        times_np64 = np.array(
            [pd.to_datetime(t, unit="s", utc=False).to_datetime64() for t in time_list],
            dtype="datetime64[ns]",
        )

        # Helper: select n points at once
        def _sel(ds: xr.Dataset) -> xr.Dataset:
            return ds.sel(
                {
                    self.lat_coord_name: xr.DataArray(lats, dims=("points",)),
                    self.lon_coord_name: xr.DataArray(lons, dims=("points",)),
                    self.time_coord_name: xr.DataArray(times_np64, dims=("points",)),
                },
                method="nearest",
            )

        waves_ds = _sel(self.ds_waves)
        currents_ds = _sel(self.ds_currents)
        wind_ds = _sel(self.ds_wind)
        era5_ds = _sel(self.ds_era5)

        # Pre-extract data-vars → {name: np.ndarray (points,)}
        def _to_dict(ds: xr.Dataset) -> dict[str, np.ndarray]:
            out = {}
            for v in ds.data_vars:
                # values already squeezed except for 'points'
                out[v] = ds[v].values  # shape (n,)
            return out

        # Pre-extract data-vars → {name: np.ndarray (points,)}
        def _to_dict(ds: xr.Dataset) -> dict[str, np.ndarray]:
            out: dict[str, np.ndarray] = {}
            for name, da in ds.data_vars.items():
                arr = da.to_numpy()  # shape (n,)
                out[name] = arr
            return out

        waves_arrs = _to_dict(waves_ds)
        currents_arrs = _to_dict(currents_ds)
        wind_arrs = _to_dict(wind_ds)
        era5_arrs = _to_dict(era5_ds)

        # Assemble per-point dicts
        results: List[Dict[str, Any]] = [{} for _ in range(n)]

        def _scatter(src: dict[str, np.ndarray]):
            for name, arr in src.items():
                # Convert dtype on the fly for Python friendliness
                if np.issubdtype(arr.dtype, np.floating):
                    arr = arr.astype(float, copy=False)
                elif np.issubdtype(arr.dtype, np.integer):
                    arr = arr.astype(int, copy=False)
                for i in range(n):
                    results[i][name] = arr[i]

        _scatter(waves_arrs)
        _scatter(currents_arrs)
        _scatter(wind_arrs)
        _scatter(era5_arrs)

        return results

    @log_timing("copernicus_weather_querier_get")
    def get(self, coords_deg: Coordinates, time: float) -> Dict[str, Any]:
        """
        Scalar convenience wrapper that now delegates to the batch path
        so we keep exactly one code-path in the long run.
        """
        return self._get_single(coords_deg, time)
