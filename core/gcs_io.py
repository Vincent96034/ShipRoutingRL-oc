import logging
import os
from io import BytesIO
from typing import Any, Callable, Optional

import xarray as xr
from google.cloud import storage

from core.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

BUCKET = os.getenv("GCS_DATA_BUCKET", "data_master_thesis")
CACHE_ENV_VAR = "GCS_DATA_CACHE_DIR"


def load_xrds(version: str, dataset: str) -> xr.Dataset:
    """Load a NetCDF dataset from GCS with optional local caching."""
    logger.info(f"Loading dataset {dataset} version {version} from GCS")
    blob = _filter_latest_version(
        _list_blobs_in_gcs(BUCKET, dataset), version, filetype=".nc"
    )

    data = _handle_cache_or_download(
        blob=blob,
        load_from_path_func=xr.open_dataset,
        load_from_bytes_func=lambda data: xr.open_dataset(BytesIO(data)),
        data_type_name="xarray.Dataset",
    )

    logger.debug(f"Loaded dataset {dataset} version {version} from GCS")
    return data


def _list_blobs_in_gcs(bucket_name: str, folder_path: str):
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    return list(bucket.list_blobs(prefix=folder_path))


def _filter_latest_version(blobs: list, version_str: str, filetype: str) -> storage.Blob:
    if not blobs:
        raise ValueError(
            f"No blobs found for {version_str} in bucket {BUCKET}. "
            "Check the dataset name."
        )

    filtered = blobs
    if version_str != "latest":
        filtered = [blob for blob in filtered if version_str in blob.name]
    filtered = [blob for blob in filtered if blob.name.endswith(filetype)]

    if not filtered:
        raise ValueError(
            f"No {filetype} blobs for version '{version_str}' found in bucket {BUCKET}."
        )

    return sorted(filtered, key=lambda x: x.generation, reverse=True)[0]


def _get_local_cache_path(blob: storage.Blob) -> Optional[str]:
    cache_dir = os.getenv(CACHE_ENV_VAR)
    if not cache_dir:
        return None
    return os.path.join(cache_dir, blob.bucket.name, blob.name)


def _handle_cache_or_download(
    blob: storage.Blob,
    load_from_path_func: Callable[[str], Any],
    load_from_bytes_func: Callable[[bytes], Any],
    data_type_name: str,
) -> Any:
    local_cache_path = _get_local_cache_path(blob)

    if local_cache_path and os.path.exists(local_cache_path):
        try:
            logger.info(f"Cache hit for {data_type_name}: {local_cache_path}")
            return load_from_path_func(local_cache_path)
        except Exception as exc:
            logger.warning(
                "Failed to read cached %s from %s. Re-downloading. Error: %s",
                data_type_name,
                local_cache_path,
                exc,
            )

    logger.info(
        "Downloading %s from gs://%s/%s",
        data_type_name,
        blob.bucket.name,
        blob.name,
    )
    buffer = BytesIO()
    blob.download_to_file(buffer)
    data_bytes = buffer.getvalue()

    if local_cache_path:
        try:
            os.makedirs(os.path.dirname(local_cache_path), exist_ok=True)
            with open(local_cache_path, "wb") as cache_file:
                cache_file.write(data_bytes)
        except Exception as exc:
            logger.warning("Failed to write cache file %s: %s", local_cache_path, exc)

    return load_from_bytes_func(data_bytes)
