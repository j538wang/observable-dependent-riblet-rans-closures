#!/usr/bin/env python3
"""Blind RANS analogue of KIT's source-native zT and velocity-shift observable.

This module reads only model fields and an independently extracted smooth DNS
*coordinate* vector. It never opens DNS U/uw response arrays.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np


SHIFTS = np.linspace(-0.1, 0.1, 2000)
EXPECTED_SMOOTH_Z_SHA256 = "62e591eff06e75decc865401707eb5bf2df95ebabaaffbe6312e71e8f14ff5ca"
NU = 0.0025


def interpolate(query: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    result = np.interp(query, x, y)
    left = query < x[0]
    right = query > x[-1]
    result[left] = y[0] + (query[left] - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
    result[right] = y[-1] + (query[right] - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])
    return result


def mean_profile(case: Path, n: int, height: float, crest: float, time: int) -> dict:
    ratio = 40 ** (1 / (n - 1))
    widths = height * (ratio - 1) / (ratio**n - 1) * ratio ** np.arange(n)
    z = crest + np.cumsum(widths) - widths / 2
    if abs(float(np.sum(widths)) - height) > 1e-12:
        raise ValueError("mesh height reconstruction")

    def read(name: str, vector: bool = False) -> np.ndarray:
        source = (case / str(time) / name).read_text(encoding="utf-8")
        hit = re.search(rf"internalField\s+nonuniform\s+List<[^>]+>\s+{n}\s*\((.*?)\)\s*;", source, re.S)
        if hit is None:
            raise ValueError(f"missing or incompatible {name}")
        rows = [line.strip().strip("()") for line in hit.group(1).splitlines() if line.strip()]
        values = np.array([[float(value) for value in row.split()] for row in rows])
        if values.shape != (n, 3 if vector else 1) or not np.isfinite(values).all():
            raise ValueError(f"invalid {name}")
        return values[:, 0]

    u = read("U", True)
    nut = read("nut")
    uw = -nut * np.gradient(u, z, edge_order=2)
    if not np.isfinite(uw).all():
        raise ValueError("invalid modeled Reynolds shear stress")
    return {"z": z, "U": u, "uw": uw, "nut": nut,
            "U_sha256": hashlib.sha256((case / str(time) / "U").read_bytes()).hexdigest(),
            "nut_sha256": hashlib.sha256((case / str(time) / "nut").read_bytes()).hexdigest()}


def source_native_shift_from_1d(smooth: dict, textured: dict, z0: np.ndarray) -> dict:
    z0 = np.asarray(z0, dtype=np.float64)
    fit = (z0 >= 0.01) & (z0 <= 0.1)
    score = (z0 >= 100 * NU) & (z0 <= 150 * NU)
    if int(np.count_nonzero(score)) != 20 or int(np.count_nonzero(fit)) != 38:
        raise ValueError("source-native fit/scoring coordinate membership drift")
    for profile in (smooth, textured):
        if not np.all(np.diff(profile["z"]) > 0):
            raise ValueError("nonmonotone model z")
        if not np.isfinite(profile["U"]).all() or not np.isfinite(profile["uw"]).all():
            raise ValueError("nonfinite model profile")
    smooth_uw = interpolate(z0[fit], smooth["z"], smooth["uw"])
    errors = np.empty(len(SHIFTS))
    for index, shift in enumerate(SHIFTS):
        predicted = interpolate(z0[fit], textured["z"] + shift, textured["uw"] / (1 + shift))
        errors[index] = np.sum((predicted - smooth_uw) ** 2)
    idx = int(np.argmin(errors))
    if idx in (0, len(SHIFTS) - 1):
        raise ValueError("virtual origin hits source search boundary")
    zt = float(SHIFTS[idx])
    u_tau = math.sqrt(1 + zt)
    smooth_u = interpolate(z0[score], smooth["z"], smooth["U"])
    corrected_u = interpolate(z0[score], textured["z"] + zt, textured["U"] / u_tau)
    return {
        "zT": zt,
        "u_tau": u_tau,
        "delta_u_plus": float(np.mean(smooth_u - corrected_u)),
        "fit_count": int(np.count_nonzero(fit)),
        "score_count": int(np.count_nonzero(score)),
        "score_min": float(z0[score][0]),
        "score_max": float(z0[score][-1]),
        "model_stress_definition": "-nut*dU/dz, second-order numpy.gradient on model cell centers",
        "KIT_dns_response_read": False,
    }


def predict_from_coordinate_file(smooth_case: Path, textured_case: Path, smooth_n: int,
                                 textured_n: int, textured_height: float, crest: float,
                                 textured_time: int, coordinate_path: Path) -> dict:
    coordinates = json.loads(coordinate_path.read_text(encoding="utf-8"))
    z_full = np.asarray(coordinates["smooth_z_full"], dtype=np.float64)
    if hashlib.sha256(z_full.tobytes()).hexdigest() != EXPECTED_SMOOTH_Z_SHA256:
        raise ValueError("KIT smooth coordinate hash mismatch")
    if len(z_full) != 320 or not np.all(np.diff(z_full) > 0):
        raise ValueError("KIT smooth full coordinate length/order drift")
    z0 = z_full[:160]
    smooth = mean_profile(smooth_case, smooth_n, 1.0, 0.0, 110000)
    textured = mean_profile(textured_case, textured_n, textured_height, crest, textured_time)
    out = source_native_shift_from_1d(smooth, textured, z0)
    out.update({"smooth_U_sha256": smooth["U_sha256"], "smooth_nut_sha256": smooth["nut_sha256"],
                "textured_U_sha256": textured["U_sha256"], "textured_nut_sha256": textured["nut_sha256"],
                "smooth_coordinate_sha256": hashlib.sha256(z_full.tobytes()).hexdigest(),
                "source_dns_response_read": False})
    return out
