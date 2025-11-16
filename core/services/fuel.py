# --- interfaces.py ---
import logging
import math
from typing import Dict, Any, List
from abc import ABC, abstractmethod

import numpy as np

from core.utils import setup_logging, log_timing, _to_vector


setup_logging()
logger = logging.getLogger(__name__)


class BasePredictiveFuelModel(ABC):
    def __init__(self, model: Any, fixed_features: Dict[str, Any] = None):
        self.model = model
        self.fixed_features = fixed_features if fixed_features else {}
        self._feature_names: List[str] = list(model.feature_names)
        self._n_features = len(self._feature_names)

    @staticmethod
    def compute_along_heading(head_u, head_v, env_u, env_v):
        return env_u * head_u + env_v * head_v

    @staticmethod
    def compute_cross_heading(head_u, head_v, env_u, env_v):
        return env_u * head_v - env_v * head_u

    def _prepare_features(self, f: Dict[str, Any]) -> Dict[str, float]:
        # 1) Pull heading vector once
        hu, hv = _to_vector(f["heading_deg"], 1)

        # 2) Build minimal feature dict
        out = {
            "sog_ms": f["speed_ms"],
            "sog_ms_3": f["speed_ms"] ** 3,
            "sog_ms_lag_1": f["speed_ms"],
            "sog_ms_roll_mean_5": f["speed_ms"],
            "hs": f["hs"],
            "tp": f["tp"],
            "hs_sw": f["hs_sw"],
            "tp_sw": f["tp_sw"],
            "wave_P_along_heading": self.compute_along_heading(
                hu, hv, f["wave_P_u"], f["wave_P_v"]
            ),
            "wave_P_cross_heading": self.compute_cross_heading(
                hu, hv, f["wave_P_u"], f["wave_P_v"]
            ),
            "wave_P_sw_along_heading": self.compute_along_heading(
                hu, hv, f["wave_P_sw_u"], f["wave_P_sw_v"]
            ),
            "wave_P_sw_cross_heading": self.compute_cross_heading(
                hu, hv, f["wave_P_sw_u"], f["wave_P_sw_v"]
            ),
            "current_5m_along_heading": self.compute_along_heading(
                hu, hv, f["current_5m_u_mag"], f["current_5m_v_mag"]
            ),
            "wind_along_heading": self.compute_along_heading(
                hu, hv, f["wind_u_mag"], f["wind_v_mag"]
            ),
            "ts": f["ts"],
            "ps": f["ps"],
        }
        for k, v in out.items():
            out[k] = np.nan_to_num(v)
        for k, v in self.fixed_features.items():
            out.setdefault(k, v)
        return out

    @abstractmethod
    def _preprocess(self, features: Dict[str, Any]) -> np.ndarray: ...

    @abstractmethod
    def _postprocess(self, pred: np.ndarray) -> float: ...

    @log_timing("predict")
    def predict(self, features: Dict[str, Any]) -> float:
        feats = self._prepare_features(features)
        data = self._preprocess(feats)
        raw = self.model.predict(data)
        return self._postprocess(raw)

    @log_timing("predict_batch")
    def predict_batch(self, features_list: List[Dict[str, Any]]) -> np.ndarray:
        """Batch predict: do ONE DMatrix instead of many."""
        n = len(features_list)
        rich_feats = [self._prepare_features(f) for f in features_list]

        # Build a 2D array (n_samples × n_features)
        X = np.empty((n, self._n_features), dtype=np.float32)
        for i, feat in enumerate(rich_feats):
            # iterate in Python, but only once per field
            for j, name in enumerate(self._feature_names):
                X[i, j] = feat[name]

        # One DMatrix for everything
        dmat = self._make_dmatrix(X)
        raw_preds = self.model.predict(dmat)

        # Postprocess
        processed = self._postprocess(raw_preds)

        if isinstance(processed, float):
            processed = np.array([processed], dtype=np.float32)
        elif isinstance(processed, np.ndarray) and processed.ndim == 0:
            processed = np.array([processed.item()], dtype=np.float32)
        return np.asarray(processed, dtype=np.float32)

    def _make_dmatrix(self, array: np.ndarray):
        """Hook for subclasses to wrap array into their own DMatrix/etc."""
        raise NotImplementedError


class XGBoostFuelModel(BasePredictiveFuelModel):
    def __init__(self, xgb_model_path: str, fixed_features: Dict[str, Any] = None):
        import xgboost as xgb
        # due to conflicts with xgboost in the environment (down to compiler code), this
        # needs to be imported here.

        model = xgb.Booster()
        model.load_model(xgb_model_path)
        logger.info(f"Loaded XGBoost model from {xgb_model_path}")
        super().__init__(model, fixed_features)
        self.xgb = xgb
        # force single-threaded Python overhead; let XGBoost parallelize internally
        self.model.set_param({"nthread": 1})

    @log_timing("_xgb_preprocess")
    def _preprocess(self, features: Dict[str, Any]):
        # single‐sample predict
        data = np.array(
            [[features[name] for name in self._feature_names]], dtype=np.float32
        )
        return self.xgb.DMatrix(data, feature_names=self._feature_names)

    @log_timing("_xgb_preprocess")
    def _preprocess(self, features: Dict[str, Any]):
        # Only needed for single-sample predict
        # Ensure the order of features matches xgb_model.feature_names
        feature_names = self.model.feature_names
        data = np.array([[features[name] for name in feature_names]], dtype=np.float32)
        return self.xgb.DMatrix(data, feature_names=feature_names)

    @log_timing("_xgb_postprocess")
    def _postprocess(self, pred: np.ndarray) -> np.ndarray | float:
        """Postprocess the prediction from XGBoost model. Accepts single or batch pred."""
        arr = np.asarray(pred, dtype=np.float32)
        if arr.ndim == 0 or arr.size == 1:
            return float(arr.ravel()[0])
        return arr

    def _make_dmatrix(self, array: np.ndarray):
        # batch‐predict entrypoint
        return self.xgb.DMatrix(array, feature_names=self._feature_names)


class MockShipFuelModel:
    """A simplified mock model for ship fuel consumption.
    Fuel rate (kg/hour) = Base(speed) + AddedByWaves + AddedByWind + AddedByCurrents.
    """

    def _normalize_angle_180(self, angle_deg: float) -> float:
        """Normalize angle to be between -180 and 180 degrees."""
        angle_deg = angle_deg % 360.0
        if angle_deg > 180.0:
            angle_deg -= 360.0
        return angle_deg

    def _get_feature(
        self, features: Dict[str, Any], key: str, default_value: Any
    ) -> Any:
        """Helper to get a feature and handle potential NaN or None values."""
        val = features.get(key, default_value)
        if isinstance(val, float) and math.isnan(val):
            return default_value
        if val is None:  # Should be caught by .get() but as an extra check
            return default_value
        return val

    def predict(self, features: Dict[str, Any]) -> float:
        # --- Extract Core Features ---
        speed_mps = self._get_feature(features, "speed_mps", 0.0)
        heading_deg = self._get_feature(features, "heading_deg", 0.0)

        # --- 1. Base Fuel Consumption (due to speed) ---
        # Based on simplified propeller law: Power ~ Speed^3
        # F_base = C_speed_coeff * speed_mps^C_speed_power + C_hotel_load
        C_speed_coeff = (
            2.5  # Adjust this to scale overall consumption (kg/hr / (m/s)^3)
        )
        C_speed_power = 3.0  # Typically around 3
        C_hotel_load_kg_h = 200.0  # Minimum consumption for hotel load (kg/hr)

        if speed_mps < 0.5:  # Below very slow speed, consider it hotel load only
            base_fuel_kg_h = C_hotel_load_kg_h
        else:
            base_fuel_kg_h = (
                C_speed_coeff * (speed_mps**C_speed_power)
            ) + C_hotel_load_kg_h

        # --- 2. Added Fuel Due to Waves ---
        added_fuel_waves_kg_h = 0.0
        # Using 'waves_hs' as the primary indicator for combined sea state
        waves_hs_m = self._get_feature(
            features, "waves_hs", 0.0
        )  # Significant wave height in meters
        # Wave direction (degrees True, "coming from")
        # Default to direct head sea (worst case) if waves_dp is missing/NaN
        waves_dp_deg = self._get_feature(
            features, "waves_dp", (heading_deg + 180.0) % 360.0
        )

        if waves_hs_m > 0.1:  # Only consider waves above a small threshold
            # Relative wave direction: 0 = following, 180 = head
            # Angle between ship's heading vector and direction waves are propagating towards
            # If waves_dp is where waves come FROM, and heading_deg is where ship goes TO
            # then a relative angle of 0 means waves are coming from ship's stern (following)
            # a relative angle of 180 means waves are coming from ship's bow (head seas)
            # rel_wave_dir_deg = abs(self._normalize_angle_180(waves_dp_deg - heading_deg))
            # Let's adjust this to be clearer: 0 for head seas, 180 for following seas for resistance factor
            angle_ship_to_wave_source_deg = self._normalize_angle_180(
                heading_deg - waves_dp_deg
            )
            # Resistance is max when wave_source is aligned with heading (angle_ship_to_wave_source_deg is near 0)
            # Resistance is min when wave_source is opposite to heading (angle_ship_to_wave_source_deg is near 180)

            wave_resistance_factor = 0.0
            # cos(0) = 1 (head/stern), cos(90) = 0 (beam), cos(180) = -1 (stern/head)
            # We want max effect for head seas (angle_ship_to_wave_source_deg around 0)
            # (1 + cos(angle_rad)) / 2 would be 1 for head, 0.5 for beam, 0 for stern
            cos_rel_wave = math.cos(
                math.radians(angle_ship_to_wave_source_deg)
            )  # 1 if waves from bow, -1 if from stern

            if cos_rel_wave > 0.5:  # Head seas (+/- 60 deg from bow)
                wave_resistance_factor = 1.5 * cos_rel_wave  # Strongest effect
            elif cos_rel_wave < -0.5:  # Following seas (+/- 60 deg from stern)
                wave_resistance_factor = 0.2 * (
                    1 - abs(cos_rel_wave)
                )  # Minimal effect, can even be negative (assist)
            else:  # Beam seas
                wave_resistance_factor = 0.8 * (
                    1 - abs(cos_rel_wave)
                )  # Moderate effect

            # Added fuel roughly proportional to speed * waves_hs^1.5 or waves_hs^2
            C_wave_impact = 6.0  # Coefficient, needs tuning
            added_fuel_waves_kg_h = (
                C_wave_impact * speed_mps * (waves_hs_m**1.5) * wave_resistance_factor
            )

        # --- 3. Added Fuel Due to Wind ---
        added_fuel_wind_kg_h = 0.0
        wind_u_mps = self._get_feature(features, "wind_u", 0.0)
        wind_v_mps = self._get_feature(features, "wind_v", 0.0)

        true_wind_speed_mps = math.sqrt(wind_u_mps**2 + wind_v_mps**2)

        if true_wind_speed_mps > 0.5:  # Only consider wind above a threshold
            # True wind direction (meteorological - "coming from", 0=N, 90=E)
            wind_dir_math_rad = math.atan2(
                wind_v_mps, wind_u_mps
            )  # Angle from East, CCW
            true_wind_from_deg = (270.0 - math.degrees(wind_dir_math_rad)) % 360.0

            # Relative wind direction (similar to waves)
            angle_ship_to_wind_source_deg = self._normalize_angle_180(
                heading_deg - true_wind_from_deg
            )
            cos_rel_wind = math.cos(
                math.radians(angle_ship_to_wind_source_deg)
            )  # 1 if wind from bow, -1 if from stern

            wind_resistance_factor = 0.0
            if cos_rel_wind > 0.5:  # Head wind
                wind_resistance_factor = 1.2 * cos_rel_wind
            elif cos_rel_wind < -0.5:  # Tail wind
                wind_resistance_factor = 0.1 * (
                    1 - abs(cos_rel_wind)
                )  # Minimal positive effect, or could be negative
            else:  # Cross wind
                wind_resistance_factor = 0.6 * (1 - abs(cos_rel_wind))

            # Added fuel roughly proportional to ApparentWindSpeed^2.
            # For simplicity, use (ShipSpeed + TrueWindSpeed)^factor_for_headwind approximation
            # This is very simplified. True apparent wind calculation is more involved.
            C_wind_impact = 0.5  # Coefficient, needs tuning
            # A very rough term for wind effect:
            # Use a combination of ship speed and wind speed to represent encounter.
            # (This is not physically accurate for apparent wind power but simple for impact)
            effective_wind_encounter_speed = (
                speed_mps * abs(cos_rel_wind) + true_wind_speed_mps
            )
            added_fuel_wind_kg_h = (
                C_wind_impact
                * (effective_wind_encounter_speed)
                * true_wind_speed_mps
                * wind_resistance_factor
            )

        # --- 4. Added Fuel Due to Currents (Simplified effect on STW efficiency) ---
        # Assumes speed_mps is Speed Through Water (STW).
        # Currents mainly affect SOG. Minor impact on fuel rate for a given STW.
        # Penalty for strong adverse current component along heading.
        added_fuel_currents_kg_h = 0.0
        current_u_mps = self._get_feature(features, "current_u", 0.0)
        current_v_mps = self._get_feature(features, "current_v", 0.0)

        if (
            abs(current_u_mps) > 0.01 or abs(current_v_mps) > 0.01
        ):  # If there's some current
            # heading_rad = math.radians(heading_deg)
            # Project current vector onto ship's heading vector
            # Ship heading unit vector: (sin(H_rad), cos(H_rad)) assuming H_rad is angle from North CW
            # Or if H_rad is math angle (from +X CCW): (cos(H_rad), sin(H_rad))
            # Let's assume heading_deg is 0=N, 90=E. Math angle for heading: (90-heading_deg)
            math_heading_rad = math.radians((90.0 - heading_deg) % 360.0)
            ship_dir_x = math.cos(math_heading_rad)
            ship_dir_y = math.sin(math_heading_rad)

            # Current vector (current_u is East (x), current_v is North (y))
            # Component of current along ship's heading: dot product
            current_effect_mps = current_u_mps * ship_dir_x + current_v_mps * ship_dir_y

            # If current_effect_mps is positive, it's helping (current in direction of heading)
            # If negative, it's adverse.
            if current_effect_mps < -0.2:  # If adverse current is more than ~0.4 knots
                C_current_impact = (
                    0.05  # e.g., 5% of base fuel per m/s of strong adverse current
                )
                added_fuel_currents_kg_h = (
                    base_fuel_kg_h * C_current_impact * abs(current_effect_mps)
                )

        # --- Total Fuel Consumption ---
        total_fuel_kg_h = (
            base_fuel_kg_h
            + added_fuel_waves_kg_h
            + added_fuel_wind_kg_h
            + added_fuel_currents_kg_h
        )

        # Ensure fuel consumption isn't negative (e.g. strong tailwind/current might make added effects negative)
        # and not less than a very minimal operational load if speed is positive
        min_operational_fuel = (
            C_hotel_load_kg_h * 0.5 if speed_mps < 0.5 else C_hotel_load_kg_h * 0.8
        )
        final_fuel_kg_h = max(min_operational_fuel, total_fuel_kg_h)

        return final_fuel_kg_h

    def predict_batch(self, features_list: List[Dict[str, Any]]) -> np.ndarray:
        """Vectorized predict used by batched ship physics."""
        return np.array([self.predict(f) for f in features_list], dtype=np.float32)
