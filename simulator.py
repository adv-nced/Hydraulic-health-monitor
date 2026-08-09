"""
simulator.py
Provides simulated/replayed 60-second hydraulic system cycles (1 reading/sec per sensor).

Two modes:
  1. Real-data replay (preferred): if data_real/real_cycles.npz exists, cycles are
     sampled from the real UCI hydraulic test-rig recordings (downsampled to 1Hz),
     filtered/nearest-matched to the requested fault severities. This is what the
     live "Simulate" demo mode uses when available - genuine recorded sensor behavior.
  2. Synthetic fallback: physically-motivated formulas generate a plausible cycle
     when no real-cycle library is present (e.g. before build_real_cycles.py has
     been run, or in environments without the raw dataset).

Sensors: PS1-6 (pressure, bar), EPS1 (motor power, W), FS1-2 (flow, l/min),
TS1-4 (temperature, C), VS1 (vibration, mm/s)

cooler   in {0,1,2}   -> "close to total failure","reduced efficiency","full efficiency"
valve    in {0,1,2,3} -> "close to total failure","severe lag","small lag","optimal switching behaviour"
pump     in {0,1,2}   -> "no leakage","weak leakage","severe leakage"
accum    in {0,1,2,3} -> "close to total failure","severely reduced pressure","slightly reduced pressure","optimal pressure"
"""
import os
import numpy as np

SENSORS = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1",
           "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1"]

CYCLE_LEN = 60  # seconds / readings per cycle

COOLER_LABELS = ["close to total failure", "reduced efficiency", "full efficiency"]
VALVE_LABELS = ["close to total failure", "severe lag", "small lag", "optimal switching behaviour"]
PUMP_LABELS = ["no leakage", "weak leakage", "severe leakage"]
ACCUM_LABELS = ["close to total failure", "severely reduced pressure", "slightly reduced pressure", "optimal pressure"]

_REAL_CYCLES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_real", "real_cycles.npz")
_real_cache = None  # lazy-loaded {sensors, labels, cycle_id}


def _load_real_cycles():
    global _real_cache
    if _real_cache is None and os.path.exists(_REAL_CYCLES_PATH):
        d = np.load(_REAL_CYCLES_PATH)
        _real_cache = {"sensors": d["sensors"], "labels": d["labels"], "cycle_id": d["cycle_id"]}
    return _real_cache


def real_cycles_available():
    return _load_real_cycles() is not None


def _pick_real_cycle(cooler, valve, pump, accum, rng):
    """Find a real recorded cycle matching the requested labels exactly; if none
    exists for that exact combination, fall back to the nearest match by total
    label distance, then pick randomly among the closest matches."""
    cache = _load_real_cycles()
    labels = cache["labels"]  # (n,4) order: cooler,valve,pump,accum
    target = np.array([cooler, valve, pump, accum])

    exact = np.where((labels == target).all(axis=1))[0]
    if len(exact) > 0:
        idx = exact[rng.integers(0, len(exact))]
    else:
        dist = np.abs(labels - target).sum(axis=1)
        min_dist = dist.min()
        candidates = np.where(dist == min_dist)[0]
        idx = candidates[rng.integers(0, len(candidates))]

    sensors = cache["sensors"][idx]  # (14, 60)
    return {s: sensors[j].astype(float) for j, s in enumerate(SENSORS)}


def _base_series(rng, base, amp, noise, n=CYCLE_LEN, freq=3.0, drift=0.0):
    t = np.linspace(0, 1, n)
    wave = base + amp * np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))
    wave = wave + drift * t
    wave = wave + rng.normal(0, noise, n)
    return wave


def _generate_synthetic_cycle(cooler, valve, pump, accum, rng):
    """Physically-motivated synthetic fallback (used only if real_cycles.npz is missing)."""
    cool_sev = cooler / 2.0
    valve_sev = valve / 3.0
    pump_sev = 1.0 - pump / 2.0
    accum_sev = accum / 3.0

    data = {}

    ps_base = 150 + 30 * pump_sev
    ps_noise = 1.2 + 2.0 * (1 - accum_sev)
    for i, name in enumerate(["PS1", "PS3", "PS4", "PS5", "PS6"]):
        amp = 8 + 6 * (1 - accum_sev)
        b = ps_base - 3 * i
        peak_boost = 15 * (1 - cool_sev)
        series = _base_series(rng, b, amp, ps_noise, freq=2.5)
        series[series.argmax()] += peak_boost if rng.random() < 0.7 else peak_boost * 0.3
        data[name] = series

    ps2_base = (ps_base - 3) + 14 * valve_sev
    ps2_amp = 3 + 14 * valve_sev
    ps2_noise = 0.8 + 0.6 * (1 - accum_sev)
    ps2_series = _base_series(rng, ps2_base, ps2_amp, ps2_noise, freq=2.5)
    ps2_peak_boost = 15 * (1 - cool_sev)
    ps2_series[ps2_series.argmax()] += ps2_peak_boost if rng.random() < 0.7 else ps2_peak_boost * 0.3
    data["PS2"] = ps2_series

    eps_base = 2700 - 250 * (1 - pump_sev)
    data["EPS1"] = _base_series(rng, eps_base, 40, 15 + 20 * (1 - pump_sev), freq=1.5)

    fs1_base = 9.0 - 1.5 * (1 - pump_sev)
    data["FS1"] = _base_series(rng, fs1_base, 0.6, 0.15 + 0.2 * (1 - pump_sev), freq=2.0)
    fs2_base = 7.0
    fs2_noise = 0.15 + 0.5 * (1 - accum_sev)
    data["FS2"] = _base_series(rng, fs2_base, 0.5 + 0.6 * (1 - accum_sev), fs2_noise, freq=2.0)

    ts_base = 38 + 20 * (1 - cool_sev)
    ts_drift = 1 + 6 * (1 - cool_sev)
    ts_noise_base = 0.3 + 1.2 * (1 - cool_sev)
    for i, name in enumerate(["TS1", "TS2", "TS3", "TS4"]):
        b = ts_base + i * 1.5
        n = ts_noise_base + (0.5 if name == "TS1" else 0.0)
        series = _base_series(rng, b, 0.5, n, freq=0.5, drift=ts_drift)
        series += 1.5 * (1 - accum_sev)
        data[name] = series

    vs1_base = 0.6 + 0.8 * (1 - pump_sev) + 0.4 * (1 - accum_sev)
    data["VS1"] = np.abs(_base_series(rng, vs1_base, 0.15, 0.1 + 0.15 * (1 - pump_sev), freq=4.0))

    return data


def generate_cycle(cooler, valve, pump, accum, rng=None):
    """Returns dict sensor_name -> np.array of length 60.
    Uses real recorded data when available (data_real/real_cycles.npz),
    otherwise falls back to the synthetic physical model."""
    if rng is None:
        rng = np.random.default_rng()
    if real_cycles_available():
        return _pick_real_cycle(cooler, valve, pump, accum, rng)
    return _generate_synthetic_cycle(cooler, valve, pump, accum, rng)


def random_cycle_labels(rng):
    return (
        int(rng.integers(0, 3)),
        int(rng.integers(0, 4)),
        int(rng.integers(0, 3)),
        int(rng.integers(0, 4)),
    )

