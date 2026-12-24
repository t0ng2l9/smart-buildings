"""Adaptive HVAC policy for the SMART Buildings competition (v2).

Original implementation for Diego, developed with AI assistance (Muse).
Runtime dependency: NumPy only.  No paid API, no external data, no pretrained
weights, and no building/station identity is used: every index, band and
normalization constant is read from ``building_meta_data`` at construction.

Interface (calibrated 2026-12-24 against the public starter kit,
github.com/smart-buildings-2026/starter-kit @ 1fb7560, Apache-2.0):

  * ``TransferPolicy(building_meta_data, action_spec)`` once per scenario,
    ``get_action(obs)`` every 5 simulated minutes returning
    ``{"continuous_action": float32[3K+2+2V] in [-1, 1],
       "discrete_action":   int32[K+1] in {0, 1}}``.
  * ``temp_indices`` / ``recirculation_indices`` are per-AHU lists;
    ``pressure_indices`` is per-AHU *plus* the hot-water differential
    pressure as its last entry; ``water_indices`` holds the single
    supply-water temperature.  ``zone_action_indices`` maps ``"VAV_N"`` to
    ``{"supply_air_damper_percentage_command": i,
       "reheat_valve_percentage_command": j}`` while
    ``ahu_zone_assignments`` maps ``"ahu_K"`` to ``["room_N", ...]``
    (room_N <-> VAV_N).  Native ranges: supply air 285-305 K, static
    pressure 0-2000 Pa, water 310-350 K, differential pressure 0-20 bar,
    percentages 0-1 (overridden by action normalization metadata when the
    names are recognizable).
  * Zone temperatures arrive standardized (generic
    ``zone_air_temperature_sensor`` mean/std in the observation
    normalization metadata); AHU outside-air / supply-air sensors and the
    zone setpoint sensors are raw kelvin; ``comfort_mode_now`` /
    ``comfort_mode_soon`` (comfort starts within 60 min) are 0/1 flags;
    ``num_occupants`` is normalized; ``hod_sin_000`` etc. encode time.

Plant physics the controller is built around (starter-kit docstring and
simulator): **the air handler can only cool** --
``supply = min(mixed_air, SAT_setpoint)`` with
``mixed = r*return + (1-r)*outside``, ``r <= 0.70``.  All heat comes from
the per-zone VAV reheat coils fed by the hot-water loop, and reheat only
delivers while air is moving, so heating also needs the fan.  Zone flow is
``damper * 2.0 * sqrt(static_pressure/2000)`` m3/s (AHU total capped),
fan power is ``flow * pressure / 0.9`` for supply plus exhaust on the
outside-air fraction, cooling electricity is thermal/COP 3.5, and the
reheat discharge is capped at 308.15 K.  Comfort regret is linear to 5 K
outside the active band and quadratic/unbounded beyond, weighted by
occupancy; energy cost and carbon carry the remaining weight.

Control design (receding-horizon flavour, no solver):
  1. schedule-aware target band: comfort / 60-min preconditioning ramp /
     recovery-aware eco setback (shallower when it is very cold or hot
     outside, because morning recovery capacity is the binding constraint),
     plus an evening coast-down widening;
  2. per-zone drift learning (EMA of temperature slope) and a short
     forecast so action starts before the band is breached;
  3. per-AHU mode from worst-zone-weighted heating/cooling demand (the
     penalty is unbounded in the worst zone, so a mean-only loop is
     exactly the wrong aggregation), with mode hysteresis;
  4. supply-air reset (only as cold as the most demanding zone needs;
     in heating the setpoint is parked high so the coil never fights the
     reheat), static-pressure reset with damper-feedback trim, and a
     proportional economizer that mixes outside air to the supply target
     only past the fan-vs-chiller breakeven;
  5. per-zone damper allocation and proportional reheat with a
     cold-supply feedforward term (temper the ventilation-floor air
     before it drags an in-band zone cold), avoiding simultaneous
     heat/cool except where a cold zone shares a cooling AHU;
  6. hot-water temperature reset from mean shortfall + air-side
     saturation + outside severity, differential-pressure reset from
     reheat demand, pump/AHU on-off with hysteresis and minimum run
     times, and a fail-safe finite action on any unexpected input.

Every tunable lives in ``DEFAULT_PARAMS`` and can be overridden through
constructor keyword arguments (used by the offline tuning harness; the
Kaggle notebook constructs with defaults).
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Native action ranges (starter-kit action normalizers).  Overridden from
# action_normalization_metadata when recognizable names are present.
SAT_RANGE_K = (285.0, 305.0)
STATIC_RANGE_PA = (0.0, 2000.0)
WATER_RANGE_K = (310.0, 350.0)
DP_RANGE_BAR = (0.0, 20.0)
FRACTION_RANGE = (0.0, 1.0)

COMFORT_DEFAULT_K = (294.0, 297.0)
ECO_DEFAULT_K = (289.0, 298.0)

DEFAULT_PARAMS: Dict[str, float] = {
    # target band shaping
    "comfort_margin_k": 0.12,     # aim this far inside the comfort edges
    "pre_widen_k": 0.25,          # preconditioning band = comfort +- this
    "pre_hours": 1.6,             # start ramping this long before morning
    "eco_drop_k": 3.2,            # night heating setback below comfort low
    "eco_drop_min_k": 1.4,        # ... but never shallower than this drop
    "eco_cold_slope": 0.055,      # drop shrinks per K below comfort outside
    "eco_rise_k": 1.6,            # night cooling setback above comfort high
    "eco_rise_min_k": 0.7,
    "eco_hot_slope": 0.05,
    "coast_hours": 0.75,          # widen band before evening end
    "coast_widen_k": 0.45,
    # forecasting / demand aggregation
    "forecast_steps": 6.0,
    "deadband_k": 0.05,
    "worst_weight_heat": 0.55,
    "worst_weight_cool": 0.62,
    "on_demand_k": 0.045,
    "off_demand_k": 0.012,
    "min_run_steps": 3.0,
    "min_off_steps": 2.0,
    # supply air / pressure / economizer
    "sat_cool_base_k": 291.2,     # SAT at zero cooling demand
    "sat_cool_gain": 3.4,         # K colder per K of cooling demand
    "sat_min_k": 285.6,
    "sat_heat_park_k": 304.0,     # heating: never let the coil cool
    "sat_mixed_k": 292.0,         # both demands present
    "pressure_base_pa": 210.0,
    "pressure_gain_pa": 160.0,    # Pa per K of AHU demand
    "pressure_max_pa": 1650.0,
    "pressure_heat_scale": 0.35,  # heating: airflow dilutes reheat
    "pressure_mixed_scale": 0.70,
    "pressure_trim": 1.0,         # 1 = damper-feedback trim enabled
    "econ_breakeven_k_per_pa": 0.0032,
    # per-zone allocation
    "damper_cool_base": 0.12,
    "damper_cool_gain": 0.45,     # per K of zone cooling error
    "damper_heat_base": 0.16,
    "damper_heat_gain": 0.16,
    "damper_mixed_cold": 0.22,    # cold zone sharing a cooling AHU
    "reheat_gain": 0.30,          # valve per K of zone heating error
    "reheat_ff_gain": 0.85,       # cold-supply tempering feedforward
    "reheat_inband_k": 0.7,       # temper when supply this far below band
    # hot water
    "water_base_frac": 0.05,
    "water_demand_gain": 0.15,    # per K mean zone shortfall
    "water_sat_gain": 0.35,       # air-side saturation term
    "water_cold_gain": 0.012,     # per K outside below comfort low
    "water_min_frac_cold": 0.62,  # floor when outside < 262 K
    "dp_base_frac": 0.06,
    "dp_gain": 0.20,              # per unit max reheat valve
    "pump_on_valve": 0.03,
}


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _finite(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _natural_key(name: Any) -> Tuple[Any, ...]:
    return tuple(int(s) if s.isdigit() else s
                 for s in re.split(r"(\d+)", str(name)))


def _encode(physical: float, rng: Tuple[float, float]) -> float:
    lo, hi = rng
    if hi <= lo:
        return 0.0
    return _clip(2.0 * (physical - lo) / (hi - lo) - 1.0, -1.0, 1.0)


def _window_kelvin(raw: Any, default: Tuple[float, float]) -> Tuple[float, float]:
    try:
        lo, hi = float(raw[0]), float(raw[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return default
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return default
    if lo < 100.0:      # Celsius window
        lo, hi = lo + 273.15, hi + 273.15
    if hi - lo < 0.5 or hi - lo > 20.0:
        return default
    return (min(lo, hi), max(lo, hi))


class AdaptiveMPCPolicy:
    """Metadata-driven HVAC controller; one instance per building/scenario."""

    def __init__(self, building_meta_data: Any = None, action_spec: Any = None,
                 **params: float) -> None:
        self.p = dict(DEFAULT_PARAMS)
        for key, value in params.items():
            if key in self.p:
                self.p[key] = float(value)
        md: Mapping[str, Any] = building_meta_data if isinstance(
            building_meta_data, Mapping) else {}
        self.metadata = md
        self.action_spec = action_spec

        # ---- action indices ----------------------------------------------
        self.temp_indices = self._index_list(md, ("temp_indices",))
        self.recirc_indices = self._index_list(
            md, ("recirculation_indices", "recirc_indices"))
        pressure_all = self._index_list(md, ("pressure_indices",))
        self.water_indices = self._index_list(md, ("water_indices",))
        self.zone_ids, self.damper_indices, self.reheat_indices = \
            self._parse_zone_actions(md)

        self.n_discrete = self._dimension(md, action_spec, "n_discrete_action",
                                          "discrete_action")
        self.n_continuous = self._dimension(md, action_spec,
                                            "n_continuous_action",
                                            "continuous_action")
        n_ahu_hint = max(len(self.temp_indices), len(self.recirc_indices))
        if self.n_discrete is None:
            self.n_discrete = n_ahu_hint + 1 if n_ahu_hint else 1
        self.n_ahus = max(0, self.n_discrete - 1)
        if n_ahu_hint and self.n_ahus == 0:
            self.n_ahus = n_ahu_hint
            self.n_discrete = self.n_ahus + 1
        if self.n_continuous is None:
            self.n_continuous = 3 * self.n_ahus + 2 + 2 * len(self.zone_ids)

        # pressure_indices carries the pump differential pressure last
        # (official layout); the synthetic layout puts it in water_indices.
        self.dp_index: Optional[int] = None
        if len(pressure_all) > self.n_ahus and self.n_ahus:
            self.pressure_indices = pressure_all[:self.n_ahus]
            self.dp_index = pressure_all[self.n_ahus]
        else:
            self.pressure_indices = pressure_all[:self.n_ahus] \
                if self.n_ahus else pressure_all
            if len(self.water_indices) >= 2:
                self.dp_index = self.water_indices[1]
        self.water_temp_index: Optional[int] = \
            self.water_indices[0] if self.water_indices else None

        # Last-resort interleaved layout if metadata indices are absent.
        if not self.temp_indices and self.n_ahus:
            k = self.n_ahus
            self.temp_indices = [3 * i for i in range(k)]
            self.pressure_indices = [3 * i + 1 for i in range(k)]
            self.recirc_indices = [3 * i + 2 for i in range(k)]
            self.water_temp_index = 3 * k
            self.dp_index = 3 * k + 1
            if not self.zone_ids:
                n_zones = max(0, (self.n_continuous - 3 * k - 2) // 2)
                base = 3 * k + 2
                self.zone_ids = [f"zone_{i}" for i in range(n_zones)]
                self.damper_indices = [base + 2 * i for i in range(n_zones)]
                self.reheat_indices = [base + 2 * i + 1 for i in range(n_zones)]
        self.n_zones = len(self.zone_ids)
        self.zone_ahu = self._parse_assignments(md)

        # ---- native ranges (metadata overrides defaults) ------------------
        self.sat_range = self._range_from_norm(md, "supply_air_temperature",
                                               SAT_RANGE_K)
        self.static_range = self._range_from_norm(md, "static_pressure",
                                                  STATIC_RANGE_PA)
        self.water_range = self._range_from_norm(md, "supply_water_temperature",
                                                 WATER_RANGE_K)
        self.dp_range = self._range_from_norm(md, "differential_pressure",
                                              DP_RANGE_BAR)

        # ---- observation structure ---------------------------------------
        self.field_names = [str(x) for x in md.get(
            "observation_field_names", []) or []]
        self.field_index = {name: i for i, name in enumerate(self.field_names)}
        obs_norm = md.get("observation_normalization_metadata") or {}
        self.obs_norm: Dict[str, Tuple[float, float]] = {}
        if isinstance(obs_norm, Mapping):
            for name, stats in obs_norm.items():
                if isinstance(stats, Mapping):
                    mean = _finite(stats.get("sample_mean", stats.get("mean")),
                                   float("nan"))
                    std = _finite(stats.get("sample_std"), float("nan"))
                    if not math.isfinite(std) and stats.get("sample_variance") \
                            is not None:
                        var = _finite(stats["sample_variance"], float("nan"))
                        std = math.sqrt(var) if var > 0 else float("nan")
                    if math.isfinite(mean) and math.isfinite(std) and std > 1e-9:
                        self.obs_norm[str(name)] = (mean, std)

        self.zone_temp_obs = [self._find_zone_temp(z) for z in self.zone_ids]
        direct = self._index_list(md, ("zone_temp_indices",))
        if len(direct) == self.n_zones and self.n_zones and \
                all(i is None for i in self.zone_temp_obs):
            # zone_temp_indices order follows field-name order, which is
            # VAV natural order in the official metadata.
            order = sorted(range(self.n_zones),
                           key=lambda i: _natural_key(self.zone_ids[i]))
            for pos, zone_pos in enumerate(order):
                self.zone_temp_obs[zone_pos] = direct[pos]

        self.outside_obs = self._find_outside()
        self.comfort_now_obs = self.field_index.get("comfort_mode_now")
        self.comfort_soon_obs = self.field_index.get("comfort_mode_soon")
        self.occupants_obs = self.field_index.get(
            "num_occupants", self.field_index.get("occupancy_count"))
        self.hod_sin = self.field_index.get("hod_sin_000")
        self.hod_cos = self.field_index.get("hod_cos_000")
        self.dow_sin = self.field_index.get("dow_sin_000")
        self.dow_cos = self.field_index.get("dow_cos_000")
        self.water_temp_obs = self.field_index.get(
            "hws_supply_water_temperature_sensor")
        self.supply_temp_obs = [self._find_ahu_field(k, "supply_air_temperature_sensor")
                                for k in range(self.n_ahus)]

        # ---- schedule / bands --------------------------------------------
        self.comfort_band = _window_kelvin(md.get("comfort_temp_window"),
                                           COMFORT_DEFAULT_K)
        self.eco_band = _window_kelvin(md.get("eco_temp_window"),
                                       ECO_DEFAULT_K)
        self.morning_start_hour = _finite(md.get("morning_start_hour"), 6.0)
        self.evening_start_hour = _finite(md.get("evening_start_hour"), 19.0)

        # ---- episode state ------------------------------------------------
        self.step_count = 0
        self.prev_zone_temp: Optional[np.ndarray] = None
        self.drift = np.zeros(max(self.n_zones, 0))
        self.ahu_on = np.zeros(max(self.n_ahus, 0), dtype=bool)
        self.ahu_state_steps = np.full(max(self.n_ahus, 0), 10 ** 6)
        self.ahu_mode = ["off"] * max(self.n_ahus, 0)
        self.pressure_trim = np.ones(max(self.n_ahus, 0))
        self.outside_ema: Optional[float] = None
        self.last_diagnostics: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # metadata parsing helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _index_list(md: Mapping[str, Any], keys: Sequence[str]) -> List[int]:
        for key in keys:
            raw = md.get(key)
            if raw is None:
                continue
            try:
                return [int(x) for x in raw]
            except (TypeError, ValueError):
                continue
        return []

    @staticmethod
    def _dimension(md: Mapping[str, Any], action_spec: Any, key: str,
                   spec_key: str) -> Optional[int]:
        if md.get(key) is not None:
            try:
                return int(md[key])
            except (TypeError, ValueError):
                pass
        spec = None
        if isinstance(action_spec, Mapping):
            spec = action_spec.get(spec_key)
        elif action_spec is not None:
            spec = getattr(action_spec, spec_key, None)
        shape = getattr(spec, "shape", None)
        if shape:
            try:
                return int(np.prod(shape))
            except (TypeError, ValueError):
                return None
        return None

    @staticmethod
    def _parse_zone_actions(md: Mapping[str, Any]
                            ) -> Tuple[List[str], List[int], List[int]]:
        raw = md.get("zone_action_indices") or md.get("zone_actions")
        zone_ids: List[str] = []
        damper: List[int] = []
        reheat: List[int] = []
        if isinstance(raw, Mapping):
            for zone in sorted(raw.keys(), key=_natural_key):
                entry = raw[zone]
                d = r = None
                if isinstance(entry, Mapping):
                    for k in ("supply_air_damper_percentage_command",
                              "damper", "damper_index"):
                        if entry.get(k) is not None:
                            d = int(entry[k]); break
                    for k in ("reheat_valve_percentage_command",
                              "reheat", "reheat_index", "valve"):
                        if entry.get(k) is not None:
                            r = int(entry[k]); break
                elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    d, r = int(entry[0]), int(entry[1])
                if d is not None and r is not None:
                    zone_ids.append(str(zone)); damper.append(d); reheat.append(r)
        elif isinstance(raw, (list, tuple)):
            for i, entry in enumerate(raw):
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    zone_ids.append(f"zone_{i}")
                    damper.append(int(entry[0])); reheat.append(int(entry[1]))
        return zone_ids, damper, reheat

    def _parse_assignments(self, md: Mapping[str, Any]) -> np.ndarray:
        assignment = np.zeros(max(self.n_zones, 0), dtype=int)
        if self.n_zones == 0 or self.n_ahus == 0:
            return assignment
        # room_N and VAV_N are the same zone; normalize both to the number.
        zone_pos: Dict[str, int] = {}
        for i, z in enumerate(self.zone_ids):
            zone_pos[z] = i
            num = re.findall(r"\d+", z)
            if num:
                zone_pos[f"#{num[-1]}"] = i
        raw = md.get("ahu_zone_assignments") or md.get("aha_zone_assignments") \
            or md.get("zone_to_ahu")
        if isinstance(raw, Mapping) and raw:
            found = 0
            for ahu_pos, ahu_id in enumerate(
                    sorted(raw.keys(), key=_natural_key)):
                if ahu_pos >= self.n_ahus:
                    break
                zones = raw[ahu_id]
                if isinstance(zones, (list, tuple)):
                    for z in zones:
                        pos = zone_pos.get(str(z))
                        if pos is None:
                            num = re.findall(r"\d+", str(z))
                            pos = zone_pos.get(f"#{num[-1]}") if num else None
                        if pos is not None:
                            assignment[pos] = ahu_pos
                            found += 1
                else:  # zone -> AHU form
                    pos = zone_pos.get(str(ahu_id))
                    if pos is not None:
                        digits = re.findall(r"\d+", str(zones))
                        if digits:
                            assignment[pos] = _clip(int(digits[-1]) - 1, 0,
                                                    self.n_ahus - 1)
                            found += 1
            if found >= max(1, self.n_zones // 2):
                return assignment
        per = int(math.ceil(self.n_zones / self.n_ahus))
        for i in range(self.n_zones):
            assignment[i] = min(i // max(per, 1), self.n_ahus - 1)
        return assignment

    @staticmethod
    def _range_from_norm(md: Mapping[str, Any], needle: str,
                         default: Tuple[float, float]) -> Tuple[float, float]:
        raw = md.get("action_normalization_metadata")
        if isinstance(raw, Mapping):
            for name, stats in raw.items():
                if needle in str(name) and isinstance(stats, Mapping):
                    lo = _finite(stats.get("min_native_value"), float("nan"))
                    hi = _finite(stats.get("max_native_value"), float("nan"))
                    if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                        return (lo, hi)
        return default

    def _find_zone_temp(self, zone: str) -> Optional[int]:
        for candidate in (f"{zone}_zone_air_temperature_sensor",
                          f"{zone}_zone_air_temperature",
                          f"{zone}_air_temperature_sensor"):
            if candidate in self.field_index:
                return self.field_index[candidate]
        return None

    def _find_outside(self) -> Optional[int]:
        for name, idx in self.field_index.items():
            if name.endswith("outside_air_temperature_sensor"):
                return idx
        return None

    def _find_ahu_field(self, k: int, suffix: str) -> Optional[int]:
        # AHU ids are 1-based in the official metadata (ahu_1 ... ahu_K).
        for candidate in (f"ahs_ahu_{k + 1}_{suffix}", f"ahu_{k + 1}_{suffix}",
                          f"ahs_ahu_{k}_{suffix}"):
            if candidate in self.field_index:
                return self.field_index[candidate]
        return None

    # ------------------------------------------------------------------
    # observation decoding
    # ------------------------------------------------------------------
    def _raw(self, obs: np.ndarray, idx: Optional[int]) -> Optional[float]:
        if idx is None or idx < 0 or idx >= obs.size:
            return None
        value = _finite(obs[idx], float("nan"))
        return value if math.isfinite(value) else None

    def _zone_temps(self, obs: np.ndarray) -> np.ndarray:
        temps = np.full(self.n_zones, np.nan)
        mean, std = self.obs_norm.get("zone_air_temperature_sensor",
                                      (295.0, 5.0))
        for i in range(self.n_zones):
            value = self._raw(obs, self.zone_temp_obs[i])
            if value is None:
                continue
            if 200.0 <= value <= 340.0:
                temps[i] = value            # already kelvin
            elif -40.0 <= value <= 60.0 and abs(value) > 6.0 and \
                    "zone_air_temperature_sensor" not in self.obs_norm:
                temps[i] = value + 273.15   # Celsius, no norm metadata
            else:
                temps[i] = value * std + mean
        return temps

    def _outside_temp(self, obs: np.ndarray, fallback: float) -> float:
        value = self._raw(obs, self.outside_obs)
        if value is None:
            return fallback
        if 180.0 <= value <= 340.0:
            return value                    # raw kelvin (official AHU sensor)
        mean, std = self.obs_norm.get("outside_air_temperature_sensor",
                                      (295.0, 10.0))
        return value * std + mean

    def _hour_day(self, obs: np.ndarray) -> Tuple[Optional[float], Optional[int]]:
        hour = day = None
        s, c = self._raw(obs, self.hod_sin), self._raw(obs, self.hod_cos)
        if s is not None and c is not None and (abs(s) > 1e-6 or abs(c) > 1e-6):
            angle = math.atan2(s, c)
            if angle < 0:
                angle += 2 * math.pi
            hour = 24.0 * angle / (2 * math.pi)
        s, c = self._raw(obs, self.dow_sin), self._raw(obs, self.dow_cos)
        if s is not None and c is not None and (abs(s) > 1e-6 or abs(c) > 1e-6):
            angle = math.atan2(s, c)
            if angle < 0:
                angle += 2 * math.pi
            day = int(math.floor(7.0 * angle / (2 * math.pi))) % 7
        return hour, day

    # ------------------------------------------------------------------
    # target band
    # ------------------------------------------------------------------
    def _target_band(self, comfort_now: bool, comfort_soon: bool,
                     hour: Optional[float], day: Optional[int],
                     outside: float) -> Tuple[float, float, str]:
        p = self.p
        c_lo, c_hi = self.comfort_band
        e_lo, e_hi = self.eco_band
        if comfort_now:
            lo, hi = c_lo + p["comfort_margin_k"], c_hi - p["comfort_margin_k"]
            # Evening coast: let the building drift toward (and slightly
            # past) the edges in the last stretch of comfort hours.
            if hour is not None and p["coast_hours"] > 0:
                remaining = self.evening_start_hour - hour
                if 0.0 <= remaining <= p["coast_hours"]:
                    frac = 1.0 - remaining / p["coast_hours"]
                    widen = p["coast_widen_k"] * frac
                    lo -= widen + p["comfort_margin_k"]
                    hi += widen + p["comfort_margin_k"]
            return lo, hi, "comfort"
        # Preconditioning: comfort_soon flag (60 min) or our own schedule
        # ramp before morning start on weekdays.
        ramp = 0.0
        if comfort_soon:
            ramp = 1.0
        elif hour is not None and (day is None or day < 5):
            until = self.morning_start_hour - hour
            if 0.0 < until <= p["pre_hours"]:
                ramp = 1.0 - until / p["pre_hours"]
        # Recovery-aware eco setback.
        drop = _clip(p["eco_drop_k"] - p["eco_cold_slope"] *
                     max(0.0, c_lo - outside),
                     p["eco_drop_min_k"], p["eco_drop_k"])
        rise = _clip(p["eco_rise_k"] - p["eco_hot_slope"] *
                     max(0.0, outside - c_hi),
                     p["eco_rise_min_k"], p["eco_rise_k"])
        eco_lo = max(e_lo, c_lo - drop)
        eco_hi = min(e_hi, c_hi + rise)
        if ramp > 0.0:
            pre_lo = c_lo - p["pre_widen_k"]
            pre_hi = c_hi + p["pre_widen_k"]
            lo = eco_lo + ramp * (pre_lo - eco_lo)
            hi = eco_hi + ramp * (pre_hi - eco_hi)
            return lo, hi, "precondition"
        return eco_lo, eco_hi, "eco"

    # ------------------------------------------------------------------
    # fail-safe
    # ------------------------------------------------------------------
    def _safe_action(self) -> Dict[str, np.ndarray]:
        continuous = np.zeros(max(self.n_continuous, 0), dtype=np.float64)
        for idx in self.temp_indices:
            if 0 <= idx < continuous.size:
                continuous[idx] = _encode(290.0, self.sat_range)
        for idx in self.pressure_indices:
            if 0 <= idx < continuous.size:
                continuous[idx] = _encode(500.0, self.static_range)
        for idx in self.recirc_indices:
            if 0 <= idx < continuous.size:
                continuous[idx] = _encode(0.7, FRACTION_RANGE)
        for idx in self.damper_indices:
            if 0 <= idx < continuous.size:
                continuous[idx] = _encode(0.4, FRACTION_RANGE)
        for idx in self.reheat_indices:
            if 0 <= idx < continuous.size:
                continuous[idx] = -1.0
        if self.water_temp_index is not None and \
                0 <= self.water_temp_index < continuous.size:
            continuous[self.water_temp_index] = _encode(335.0, self.water_range)
        if self.dp_index is not None and 0 <= self.dp_index < continuous.size:
            continuous[self.dp_index] = _encode(0.3, FRACTION_RANGE)
        discrete = np.ones(max(self.n_discrete, 0), dtype=np.int32)
        return {"continuous_action": continuous.astype(np.float32),
                "discrete_action": discrete}

    # ------------------------------------------------------------------
    # main control step
    # ------------------------------------------------------------------
    def get_action(self, obs: Any) -> Dict[str, np.ndarray]:
        try:
            return self._get_action(obs)
        except Exception:
            return self._safe_action()

    def _get_action(self, obs: Any) -> Dict[str, np.ndarray]:
        p = self.p
        obs_arr = np.asarray(obs, dtype=np.float64).ravel()
        obs_arr = np.where(np.isfinite(obs_arr), obs_arr, 0.0)
        self.step_count += 1

        zone_temp = self._zone_temps(obs_arr)
        if self.n_zones == 0 or not np.any(np.isfinite(zone_temp)):
            return self._safe_action()
        median_temp = float(np.nanmedian(zone_temp))
        zone_temp = np.where(np.isfinite(zone_temp), zone_temp, median_temp)
        zone_temp = np.clip(zone_temp, 240.0, 340.0)

        outside = self._outside_temp(obs_arr, median_temp)
        outside = _clip(outside, 200.0, 340.0)
        self.outside_ema = outside if self.outside_ema is None else \
            0.97 * self.outside_ema + 0.03 * outside
        hour, day = self._hour_day(obs_arr)
        comfort_now_raw = self._raw(obs_arr, self.comfort_now_obs)
        comfort_soon_raw = self._raw(obs_arr, self.comfort_soon_obs)
        if comfort_now_raw is None:
            comfort_now = bool(day is not None and day < 5 and hour is not None
                               and self.morning_start_hour <= hour
                               < self.evening_start_hour)
            comfort_soon = False
        else:
            comfort_now = comfort_now_raw > 0.5
            comfort_soon = bool(comfort_soon_raw is not None
                                and comfort_soon_raw > 0.5)
        band_lo, band_hi, phase = self._target_band(
            comfort_now, comfort_soon, hour, day, outside)
        c_lo, c_hi = self.comfort_band

        # Drift learning + short forecast.
        if self.prev_zone_temp is not None and \
                self.prev_zone_temp.shape == zone_temp.shape:
            slope = np.clip(zone_temp - self.prev_zone_temp, -0.4, 0.4)
            self.drift = 0.82 * self.drift + 0.18 * slope
        self.prev_zone_temp = zone_temp.copy()
        forecast = zone_temp + self.drift * p["forecast_steps"]
        heat_err = np.maximum(band_lo - zone_temp,
                              0.8 * (band_lo - forecast))
        cool_err = np.maximum(zone_temp - band_hi,
                              0.8 * (forecast - band_hi))
        heat_err = np.maximum(heat_err - p["deadband_k"], 0.0)
        cool_err = np.maximum(cool_err - p["deadband_k"], 0.0)

        water_temp_obs = self._raw(obs_arr, self.water_temp_obs)
        water_now = water_temp_obs if water_temp_obs is not None and \
            290.0 < water_temp_obs < 370.0 else 335.0

        continuous = np.zeros(max(self.n_continuous, 0), dtype=np.float64)
        discrete = np.zeros(max(self.n_discrete, 0), dtype=np.int32)
        # Resting state for every zone actuator (0 would be half-open).
        for idx in self.damper_indices:
            if 0 <= idx < continuous.size:
                continuous[idx] = _encode(0.10, FRACTION_RANGE)
        for idx in self.reheat_indices:
            if 0 <= idx < continuous.size:
                continuous[idx] = -1.0

        max_reheat = 0.0
        heating_efforts: List[float] = []
        modes: List[str] = []
        for k in range(self.n_ahus):
            zones = np.where(self.zone_ahu == k)[0]
            if zones.size == 0:
                modes.append("off")
                continue
            h, c = heat_err[zones], cool_err[zones]
            heat_d = float(p["worst_weight_heat"] * h.max()
                           + (1 - p["worst_weight_heat"]) * h.mean())
            cool_d = float(p["worst_weight_cool"] * c.max()
                           + (1 - p["worst_weight_cool"]) * c.mean())
            demand = max(heat_d, cool_d)
            heating_efforts.append(heat_d)

            # Mode with hysteresis: a cold zone can be rescued by reheat
            # under a cooling AHU, a hot zone cannot be rescued under a
            # heating one, so cooling wins ties.
            prev_mode = self.ahu_mode[k]
            if cool_d >= heat_d * 0.92:
                mode = "cool"
            elif heat_d > cool_d * 1.35 or prev_mode != "cool":
                mode = "heat"
            else:
                mode = "cool"
            if heat_d > 0.05 and cool_d > 0.05 and \
                    min(heat_d, cool_d) > 0.45 * max(heat_d, cool_d):
                mode = "mixed"

            self.ahu_state_steps[k] += 1
            want_on = demand > p["on_demand_k"] or \
                (self.ahu_on[k] and demand > p["off_demand_k"])
            if want_on != self.ahu_on[k] and demand <= 2.0:
                if self.ahu_on[k] and \
                        self.ahu_state_steps[k] < p["min_run_steps"]:
                    want_on = True
                if not self.ahu_on[k] and \
                        self.ahu_state_steps[k] < p["min_off_steps"]:
                    want_on = False
            if want_on != self.ahu_on[k]:
                self.ahu_on[k] = want_on
                self.ahu_state_steps[k] = 0
            discrete[k] = 1 if self.ahu_on[k] else 0
            if not self.ahu_on[k]:
                self.ahu_mode[k] = "off"
                modes.append("off")
                self._set(continuous, self.temp_indices, k,
                          _encode(p["sat_heat_park_k"], self.sat_range))
                self._set(continuous, self.pressure_indices, k, -1.0)
                self._set(continuous, self.recirc_indices, k,
                          _encode(0.7, FRACTION_RANGE))
                continue
            self.ahu_mode[k] = mode
            modes.append(mode)
            zone_mean = float(np.mean(zone_temp[zones]))
            return_temp = zone_mean

            # ---- supply-air temperature --------------------------------
            if mode == "cool":
                sat = _clip(p["sat_cool_base_k"] - p["sat_cool_gain"] * cool_d,
                            p["sat_min_k"], 292.5)
            elif mode == "mixed":
                sat = _clip(p["sat_mixed_k"] - 1.5 * cool_d, 288.0, 294.0)
            else:
                sat = p["sat_heat_park_k"]
            self._set(continuous, self.temp_indices, k,
                      _encode(sat, self.sat_range))

            # ---- static pressure ---------------------------------------
            p_scale = p["pressure_heat_scale"] if mode == "heat" else \
                p["pressure_mixed_scale"] if mode == "mixed" else 1.0
            pressure = _clip(p["pressure_base_pa"]
                             + p["pressure_gain_pa"] * demand * p_scale,
                             200.0, p["pressure_max_pa"])
            if p["pressure_trim"] > 0:
                pressure *= float(self.pressure_trim[k])
                pressure = _clip(pressure, 200.0, 2000.0)
            self._set(continuous, self.pressure_indices, k,
                      _encode(pressure, self.static_range))

            # ---- recirculation / economizer ----------------------------
            if mode == "heat" or outside >= return_temp:
                recirc = 0.7
            else:
                breakeven = max(pressure, 200.0) * p["econ_breakeven_k_per_pa"]
                if return_temp - outside <= breakeven:
                    recirc = 0.7
                else:
                    target = max(sat, band_lo - 1.0)
                    if return_temp <= target:
                        recirc = 0.7
                    else:
                        f_out = _clip((return_temp - target)
                                      / max(return_temp - outside, 0.5),
                                      0.3, 1.0)
                        recirc = 1.0 - f_out
            self._set(continuous, self.recirc_indices, k,
                      _encode(recirc, FRACTION_RANGE))

            # Effective supply temperature the zones will actually see.
            mixed = recirc * return_temp + (1.0 - recirc) * outside
            supply = min(mixed, sat)

            # ---- per-zone dampers + reheat ------------------------------
            damper_cmds = []
            for z in zones:
                if mode == "cool":
                    if cool_err[z] > 0.02:
                        damper = _clip(p["damper_cool_base"]
                                       + p["damper_cool_gain"] * cool_err[z],
                                       0.10, 1.0)
                        reheat = 0.0
                    elif heat_err[z] > 0.02:
                        damper = p["damper_mixed_cold"]
                        reheat = _clip(p["reheat_gain"] * heat_err[z]
                                       + self._temper_ff(supply, water_now,
                                                         band_lo),
                                       0.0, 1.0)
                    else:
                        damper, reheat = 0.10, 0.0
                elif mode == "heat":
                    if heat_err[z] > 0.02:
                        damper = _clip(p["damper_heat_base"]
                                       + p["damper_heat_gain"] * heat_err[z],
                                       0.10, 1.0)
                        reheat = _clip(p["reheat_gain"] * heat_err[z]
                                       + self._temper_ff(supply, water_now,
                                                         band_lo),
                                       0.0, 1.0)
                    elif cool_err[z] > 0.02:
                        damper, reheat = 0.10, 0.0
                    else:
                        damper = 0.10
                        reheat = self._temper_ff(supply, water_now, band_lo) \
                            if zone_temp[z] < band_lo + p["reheat_inband_k"] \
                            else 0.0
                else:  # mixed
                    if cool_err[z] > 0.02:
                        damper = _clip(p["damper_cool_base"]
                                       + p["damper_cool_gain"] * cool_err[z],
                                       0.10, 1.0)
                        reheat = 0.0
                    elif heat_err[z] > 0.02:
                        damper = p["damper_mixed_cold"]
                        reheat = _clip(p["reheat_gain"] * heat_err[z]
                                       + self._temper_ff(supply, water_now,
                                                         band_lo),
                                       0.0, 1.0)
                    else:
                        damper, reheat = 0.10, 0.0
                damper_cmds.append(damper)
                max_reheat = max(max_reheat, float(reheat))
                d_idx = self.damper_indices[z]
                r_idx = self.reheat_indices[z]
                if 0 <= d_idx < continuous.size:
                    continuous[d_idx] = _encode(damper, FRACTION_RANGE)
                if 0 <= r_idx < continuous.size:
                    continuous[r_idx] = _encode(reheat, FRACTION_RANGE)

            # Damper-feedback pressure trim: keep the most-open damper
            # near 0.9; excess pressure is pure fan cost.
            if p["pressure_trim"] > 0 and damper_cmds and demand > 0.03:
                most_open = max(damper_cmds)
                if most_open < 0.72:
                    self.pressure_trim[k] = max(0.55,
                                                self.pressure_trim[k] * 0.985)
                elif most_open > 0.97 and demand > 0.35:
                    self.pressure_trim[k] = min(1.45,
                                                self.pressure_trim[k] * 1.02)
                else:
                    self.pressure_trim[k] += (1.0 - self.pressure_trim[k]) * 0.01

        # ---- hot-water system -------------------------------------------
        mean_shortfall = float(np.mean(heat_err)) if self.n_zones else 0.0
        pump_on = max_reheat > p["pump_on_valve"]
        if self.n_discrete > self.n_ahus:
            discrete[self.n_ahus] = 1 if pump_on else 0
        if self.water_temp_index is not None and \
                0 <= self.water_temp_index < continuous.size:
            if pump_on or mean_shortfall > 0.03:
                saturation = float(np.quantile(heating_efforts, 0.25)) \
                    if heating_efforts else 0.0
                frac = p["water_base_frac"] \
                    + p["water_demand_gain"] * mean_shortfall \
                    + p["water_sat_gain"] * _clip(saturation, 0.0, 1.2) \
                    + p["water_cold_gain"] * max(0.0, c_lo - outside)
                if outside < 262.0:
                    frac = max(frac, p["water_min_frac_cold"])
                water_set = self.water_range[0] + _clip(frac, 0.0, 1.0) * \
                    (self.water_range[1] - self.water_range[0])
            else:
                water_set = self.water_range[0]
            continuous[self.water_temp_index] = _encode(water_set,
                                                        self.water_range)
        if self.dp_index is not None and 0 <= self.dp_index < continuous.size:
            dp_frac = _clip(p["dp_base_frac"] + p["dp_gain"] * max_reheat,
                            0.02, 1.0) if pump_on else 0.0
            # Synthetic layout encodes DP as a fraction; official as bar.
            if self.dp_range[1] > 2.0:
                continuous[self.dp_index] = _encode(
                    dp_frac * self.dp_range[1], self.dp_range)
            else:
                continuous[self.dp_index] = _encode(dp_frac, FRACTION_RANGE)

        continuous = np.clip(np.where(np.isfinite(continuous), continuous, 0.0),
                             -1.0, 1.0)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        self.last_diagnostics = {
            "step": self.step_count, "phase": phase,
            "outside_k": round(float(outside), 2),
            "band_k": (round(float(band_lo), 2), round(float(band_hi), 2)),
            "max_heat_err_k": round(float(np.max(heat_err)), 3),
            "max_cool_err_k": round(float(np.max(cool_err)), 3),
            "ahu_modes": modes, "pump_on": bool(pump_on),
            "max_reheat": round(float(max_reheat), 3),
        }
        return {"continuous_action": continuous.astype(np.float32),
                "discrete_action": discrete}

    def _temper_ff(self, supply: float, water: float, band_lo: float) -> float:
        """Reheat valve feedforward to temper cold supply air.

        Discharge after the coil is ``supply + eff*(water-supply)``; to
        discharge near the band's lower edge needs
        ``eff = (band_lo - supply)/(water - supply)``.  Valve opening is
        roughly proportional to the required effectiveness at moderate
        airflow, scaled by a tunable gain.
        """
        if supply >= band_lo - 0.5:
            return 0.0
        gap = max(water - supply, 5.0)
        eff_needed = _clip((band_lo - 0.5 - supply) / gap, 0.0, 0.85)
        return _clip(self.p["reheat_ff_gain"] * eff_needed, 0.0, 0.9)

    @staticmethod
    def _set(continuous: np.ndarray, indices: Sequence[int], k: int,
             value: float) -> None:
        if k < len(indices) and 0 <= indices[k] < continuous.size:
            continuous[indices[k]] = value


# Friendly alias matching the starter-kit class name (plain class locally;
# the Kaggle notebook wraps this logic in the gateway Policy subclass).
TransferPolicy = AdaptiveMPCPolicy

__all__ = ["AdaptiveMPCPolicy", "TransferPolicy", "DEFAULT_PARAMS"]
