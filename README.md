# Ship Routing RL

This repository contains the components that were used in my thesis to train
deep reinforcement-learning agents for fuel-efficient ship routing.

- `core/env/` – Gymnasium environments, physics integration and rendering
- `core/services/` – pluggable weather, land and fuel-consumption providers
- `core/common/` – shared coordinate utilities and dataclasses
- `core/config.py` / `core/env_config.py` – configuration loaders (YACS + Pydantic)
- `scripts/` – entry points for training, evaluation, resuming and benchmarking
- `tests/` – regression tests for the environment and geometry helpers

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Quick Demo

You can run the environment end-to-end without any external datasets by
executing the bundled example:

```bash
python scripts/example_simulation.py
```

It wires in a constant-weather provider plus the `MockShipFuelModel`, so it
works out of the box.

## Usage

Run training with a YAML config (see `configs/` for examples):

```bash
python scripts/train_agent.py --config_src=configs/experiments_v2/baseline.yaml
```

Resume from a checkpoint:

```bash
python scripts/resume_agent.py --config_src=...
```

Evaluate a trained agent:

```bash
python scripts/eval_agent.py --model-dir artifacts/my_run
```

## Wiring Real Grid Data

To use the Copernicus-style NetCDF grids instead of the mock provider:

1. **Prepare the datasets** – preprocess the weather, current, wind and ERA5
   grids so they match the variable names used in `core/services/weather.py`
   (e.g. `wave_*`, `current_*`, `wind_*`). Store the resulting NetCDF files
   either locally or in your preferred GCS bucket.
2. **Configure access** – copy `.env.example` to `.env` and set any required
   credentials such as `GOOGLE_APPLICATION_CREDENTIALS`, `GCS_DATA_BUCKET` and
   an optional `GCS_DATA_CACHE_DIR` for local caching.
3. **Point the config to your assets** – edit the YAML passed to
   `--config_src` so that `data.version`, `data.use_chunking`,
   `data.load_into_memory`, and `model.fuel_model_path` match your assets.
   `data.fixed_features` should contain the static inputs expected by the
   surrogate fuel model.
4. **Adjust the weather querier paths if needed** – `scripts/train_agent.py`
   instantiates `CopernicusWeatherQuerier`; update its arguments or inject CLI
   overrides (e.g. `--data.version=my_version`) to point to new files.

With those steps the environment will pull high-resolution grid data inside
`ShipRouteEnv`, and the training scripts behave exactly like the original
thesis setup.

## Tests

```bash
pytest
```

## Notes

The repo expects access to preprocessed NetCDF weather/current datasets on
Google Cloud Storage. See `core/services/weather.py` for the exact paths and
override options. When these datasets are unavailable, fall back to the
`MockShipFuelModel` and provide your own `WeatherQuerier` implementation.
