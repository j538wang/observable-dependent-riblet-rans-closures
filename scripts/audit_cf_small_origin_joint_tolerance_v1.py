"""Predict both terms of the constant-slip feasibility condition."""

import math
from pathlib import Path

import numpy as np

from run_cf_scalar_spatial_size_v1 import ROOT, digest, read, save


CONFIG = ROOT / "inputs/cf_small_origin_joint_tolerance_20261202_v1.json"
OUT = ROOT / "results/cf_small_origin_joint_tolerance_20261202_v1"


def trap_mean(y, v):
    return float(np.trapz(v, y) / (y[-1]-y[0]))


def samples(record, y):
    f = np.array(record["y_faces_plus"])
    return np.interp(y, (f[:-1]+f[1:])/2, record["U_plus"])


def main():
    spec = read(CONFIG)
    source = ROOT / spec["source"]
    reference = read(source)
    if reference["small_origin_status"] != "PASS_BOUNDED_LINEAR_PREDICTION":
        raise ValueError("Requires the original qualified one-sided fit")
    a, b = spec["near_band_plus"]
    near = np.linspace(a,b,2001)
    x1,x2 = spec["outer_integer_band_plus"]
    outer = np.arange(x1,x2+1)
    eps_o = spec["outer_tolerance_plus"]
    result = {"status": "PASS_JOINT_LINEAR_PREDICTION_MODEL_ONLY", "grids": {},
              "inputs": {str(p.relative_to(ROOT)): digest(p) for p in (source,CONFIG,Path(__file__))}}
    failed = False
    for n, grid in reference["grids"].items():
        fields = grid["offset_profiles"]
        v0, e0 = (samples(fields["0"], y) for y in (near,outer))
        l0,l1 = spec["fit_offsets_plus"]
        r,s = (fields[str(l)] for l in (l0,l1))
        vn = 2*(samples(r, near)-v0)/l0 - (samples(s,near)-v0)/l1
        ve = 2*(samples(r, outer)-e0)/l0 - (samples(s,outer)-e0)/l1
        mean = trap_mean(near,vn)
        centred = vn-mean
        kn = math.sqrt(trap_mean(near, centred**2))
        kg = abs(float(ve.mean())-mean)
        if not math.isclose(kn,grid["fit"]["limiting_rms_slope"],rel_tol=1e-12,abs_tol=1e-12):
            raise ValueError("Near-band estimate differs from retained estimate")
        band = result["grids"][n] = {"Kn":kn,"Kg":kg,"withheld":{},"near_y_plus":near.tolist()}
        for offset in spec["withheld_offsets_plus"]:
            row = fields[str(offset)]
            dn, do = samples(row,near)-v0, samples(row,outer)-e0
            mu = trap_mean(near,dn)
            profile = dn-mu
            actual = math.sqrt(trap_mean(near,profile**2))
            observed_gap = abs(float(do.mean())-mu)
            predicted_gap = kg*offset
            pred = math.hypot(kn*offset,max(predicted_gap-eps_o,0))
            fitted = math.hypot(actual,max(observed_gap-eps_o,0))
            e_gap = abs(predicted_gap-observed_gap)/observed_gap
            e_rms = abs(pred-fitted)/fitted
            feasible = {str(limit): [bool(fitted<=limit),bool(pred<=limit)]
                        for limit in spec["near_tolerances_plus"]}
            failed |= max(e_gap,e_rms) > spec["maximum_relative_metric_error"] or any(
                actual_state!=model_state for actual_state,model_state in feasible.values())
            band["withheld"][str(offset)] = dict(
                measured_gap=observed_gap,predicted_gap=predicted_gap,
                measured_constrained_rms=fitted,predicted_constrained_rms=pred,
                relative_gap_error=e_gap,relative_constrained_rms_error=e_rms,
                measured_profile=profile.tolist(),predicted_profile=(centred*offset).tolist(),
                relative_profile_error=math.sqrt(trap_mean(near,(profile-centred*offset)**2))/actual,
                feasibility_actual_predicted=feasible)
    if failed:
        result["status"] = "FAIL_RETAINED_JOINT_LINEAR_PREDICTION"
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/"result.json",result)
    print(result["status"])


if __name__ == "__main__":
    main()
