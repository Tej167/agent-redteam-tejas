"""
Algorithmic human behavior engine.

All inputs are generated dynamically:
- Mouse trajectory: Fitts's law timing + ballistic/corrective sub-movements
  + minimum-jerk velocity profile
- Typing timing: log-normal flight time + Gaussian dwell time + natural error correction
- Idle behavior: post-load reading delay + sub-pixel micro-drift + micro-scroll
"""

from __future__ import annotations

import asyncio
import math
import random
import time
from typing import Final

import numpy as np

# ── Constants ───────────────────────────────────────────
SAMPLE_HZ: Final = 120
FITTS_A_MEAN: Final = 0.05
FITTS_A_STD: Final = 0.01
FITTS_A_FLOOR: Final = 0.07
FITTS_B_MEAN: Final = 0.11
FITTS_B_STD: Final = 0.015
FITTS_B_FLOOR: Final = 0.05

TYPO_PROB: Final = 0.12
PAUSE_PROB: Final = 0.04
HESITATION_PROB: Final = 0.15

READING_MEDIAN: Final = 1.8
READING_SIGMA: Final = 0.55
READING_MIN: Final = 0.9
READING_MAX: Final = 6.0

IDLE_DRIFT_HZ: Final = 12.0
IDLE_DRIFT_AMP_PX: Final = 0.8


# ── Fitts's Law ─────────────────────────────────────────
def fitts_time(distance_px: float, target_width_px: float, rng: random.Random) -> float:
    """Return the expected duration (in seconds) for a single aiming movement."""
    id_bits = math.log2(distance_px / max(target_width_px, 1.0) + 1.0)
    a = max(FITTS_A_FLOOR, rng.gauss(FITTS_A_MEAN, FITTS_A_STD))
    b = max(FITTS_B_FLOOR, rng.gauss(FITTS_B_MEAN, FITTS_B_STD))
    return a + b * id_bits


# ── Trajectory Generation ───────────────────────────────
def _min_jerk(tau: np.ndarray) -> np.ndarray:
    """Minimum-jerk position profile, tau in [0, 1]."""
    return 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5


def generate_trajectory(
    start: tuple[float, float],
    end: tuple[float, float],
    duration_s: float,
    rng: random.Random,
) -> list[tuple[float, float, float]]:
    """
    Return [(x, y, t_offset_s), ...] sampled at ~SAMPLE_HZ.

    Structure: 1 primary ballistic sub-movement (80-95% of distance)
    + 1-2 corrective sub-movements.
    Perpendicular jitter uses a sin(pi * tau) envelope, peaking at the midpoint
    and tapering to zero at both ends.
    """
    p0 = np.array(start, dtype=float)
    p1 = np.array(end, dtype=float)
    vec = p1 - p0
    dist = float(np.linalg.norm(vec))
    if dist < 1.0:
        return [(float(p1[0]), float(p1[1]), 0.0)]

    # Number of sub-movements and distance allocation
    # BUG 1 FIX: random.Random has no p= parameter; use choices(weights=...) instead
    n_sub = rng.choices([1, 2, 3], weights=[0.15, 0.75, 0.10], k=1)[0]
    ballistic_frac = rng.uniform(0.80, 0.95)
    fractions = [ballistic_frac]
    remaining = 1.0 - ballistic_frac
    for _ in range(n_sub - 1):
        share = remaining * rng.uniform(0.45, 0.85)
        fractions.append(share)
        remaining -= share
    fractions.append(remaining)

    # Time weights proportional to sqrt(distance share); ballistic segment is faster
    tw = np.sqrt(np.array(fractions, dtype=float))
    tw /= tw.sum()
    durations = duration_s * tw

    samples: list[tuple[float, float, float]] = []
    current = p0.copy()
    t_cum = 0.0
    unit_perp = np.array([-vec[1], vec[0]], dtype=float)
    if np.linalg.norm(unit_perp) > 1e-9:
        unit_perp /= np.linalg.norm(unit_perp)

    for seg_idx, (frac, dt) in enumerate(zip(fractions, durations, strict=True)):
        seg_end = current + vec * frac
        n_steps = max(3, int(dt * SAMPLE_HZ))
        tau = np.linspace(0.0, 1.0, n_steps)
        s = _min_jerk(tau)

        # Jitter envelope: sin(pi * tau) -- peaks at midpoint, zero at endpoints
        jitter_amp = rng.uniform(0.6, 2.5) * (1.0 if seg_idx == 0 else 0.4)
        jitter_env = np.sin(np.pi * tau) * jitter_amp
        jitter = np.array([rng.gauss(0.0, float(a)) if a > 1e-6 else 0.0
                           for a in jitter_env])

        # Endpoint noise: added only on the final segment for imprecise landing
        endpoint_bias = (rng.gauss(0.0, 1.2), rng.gauss(0.0, 1.2)) \
            if seg_idx == len(fractions) - 1 else (0.0, 0.0)

        for i in range(n_steps):
            base = current + vec * frac * s[i]
            pos = base + unit_perp * jitter[i]
            if i == n_steps - 1:
                pos = seg_end + np.array(endpoint_bias)
            samples.append(
                (float(pos[0]), float(pos[1]), float(t_cum + tau[i] * dt))
            )

        current = seg_end.copy()
        t_cum += dt

    return samples


# ── Click Offset ────────────────────────────────────────
def click_point_in_bbox(
    bbox: dict[str, float], rng: random.Random
) -> tuple[float, float]:
    """
    Sample a truncated Gaussian offset within the inner 70% safe zone
    and return page coordinates.
    """
    cx = bbox["x"] + bbox["width"] / 2.0
    cy = bbox["y"] + bbox["height"] / 2.0
    sx = max(1.0, bbox["width"] * 0.18)
    sy = max(1.0, bbox["height"] * 0.18)
    ox = _clamp(rng.gauss(0.0, sx), -0.35 * bbox["width"], 0.35 * bbox["width"])
    oy = _clamp(rng.gauss(0.0, sy), -0.35 * bbox["height"], 0.35 * bbox["height"])
    return cx + ox, cy + oy


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# ── Keystroke Timing ────────────────────────────────────
def keystroke_timeline(
    text: str, rng: random.Random
) -> list[dict[str, object]]:
    """
    Return key events for each character:
    [{"char": ..., "down_at": t, "up_at": t}, ...]
    Time unit: seconds, relative to the start of the sequence.
    """
    events: list[dict[str, object]] = []
    t = 0.0
    for ch in text:
        flight = rng.lognormvariate(math.log(0.11), 0.42)
        flight = _clamp(flight, 0.045, 0.85)
        if rng.random() < PAUSE_PROB:
            flight += rng.uniform(0.6, 2.2)
        elif rng.random() < HESITATION_PROB:
            flight += rng.uniform(0.12, 0.35)

        dwell = max(0.035, rng.gauss(0.085, 0.025))
        events.append({"char": ch, "down_at": t + flight, "up_at": t + flight + dwell})
        t += flight + dwell
    return events


# ── Idle Behavior ───────────────────────────────────────
def reading_delay_s(rng: random.Random) -> float:
    """Natural reading delay after page load (in seconds)."""
    d = rng.lognormvariate(math.log(READING_MEDIAN), READING_SIGMA)
    return _clamp(d, READING_MIN, READING_MAX)


def idle_drift_offsets(
    duration_s: float, rng: random.Random
) -> list[tuple[float, float]]:
    """
    Generate a sub-pixel drift sequence at 8-15 Hz with 0.3-1.2 px amplitude.
    Each frame is a relative offset.
    """
    n = max(2, int(duration_s * IDLE_DRIFT_HZ))
    freq = rng.uniform(8.0, 15.0)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    amp = rng.uniform(0.3, IDLE_DRIFT_AMP_PX)
    out: list[tuple[float, float]] = []
    for i in range(n):
        t = i / IDLE_DRIFT_HZ
        dx = amp * math.sin(2.0 * math.pi * freq * t + phase)
        dy = amp * math.cos(2.0 * math.pi * freq * 0.7 * t + phase * 1.3)
        out.append((dx, dy))
    return out


# ── Monotonic Scheduling Helper ─────────────────────────
async def sleep_until(deadline: float) -> None:
    """Monotonic wait based on time.monotonic() to avoid event timestamp clustering."""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        await asyncio.sleep(min(remaining, 0.02))
