"""Replay the illustrative E1, VO-SA and D decisions without flow solves."""

import argparse
import json
from pathlib import Path

from audit_cf_observable_selection_final_v1 import constrained
from select_cf_riblet_slip_v1 import load_library, select


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PAIR = RESULTS / "cf_joint_pair_predns_v1/pair.json"
SCORES = RESULTS / "cf_submission_freeze_20261208_v1/vo_sa_geometry.json"
LIBRARY = RESULTS / "cf_tolerance_revision_20261207_v1/sa_response_library_160.csv"
NEAR_SHEAR_CASES = [(0.50, 0.06), (0.25, 0.03), (0.003, 0.0005), (0.0004, 0.0001)]


def run():
    saved = json.loads(SCORES.read_text(encoding="utf-8"))
    pair = json.loads(PAIR.read_text(encoding="utf-8"))
    library = load_library(LIBRARY)
    outer, near, shear = saved["tolerances_outer_near_shear"]
    cases = {}
    screens = {}
    for n, scores in saved["grids"].items():
        cases[n] = {}
        for geometry, arms in scores.items():
            representations = {"E1": arms["E1"], "VO-SA": arms["geometry_anchored_VO_SA"]}
            chosen = [
                next((name for name, record in representations.items()
                      if all(value <= limit for value, limit in
                             zip(record["scores_outer_near_shear"], (outer, en, et)))), "D")
                for en, et in NEAR_SHEAR_CASES
            ]
            cases[n][geometry] = {"selection": chosen, "VO_SA_margins": representations["VO-SA"]["margins"]}
    for geometry in pair["geometries"]:
        name = geometry["name"]
        origin = geometry["origin"]["l_T_plus"]
        mean_origin = geometry["origin"]["l_U_plus"]
        centred, mean_near, mean_outer, shear_rms = map(float, library(origin))
        best_near, _ = constrained(
            [centred, mean_near + mean_origin, mean_outer + mean_origin], outer, (0.0, float("inf"))
        )
        decision = select(library, origin, mean_origin, 0.0, outer, near, (0.0, float("inf")), shear=shear)
        assert centred - 0.0005 > near and decision["decision"] == "infeasible"
        screens[name] = {
            "origin": origin, "E_min": centred, "E_min_empirical_lower": centred - 0.0005,
            "E_constrained": float(best_near), "E_tau": shear_rms, "selector": decision,
        }
    for grid in cases.values():
        assert {tuple(row["selection"]) for row in grid.values()} == {
            ("E1", "VO-SA", "VO-SA", "D"), ("E1", "E1", "VO-SA", "D")
        }
    query = dict(slip_origin=2.0, delta_pressure=0.0, outer=outer, near=near, box=(0.0, float("inf")))
    negative = select(library, -0.1, **query)
    outside = select(library, 2.1, **query)
    assert negative["decision"] == "not_applicable"
    assert outside["decision"] == "undetermined" and outside["reason"] == "outside_library"
    return {
        "outer_velocity_tolerance": outer, "near_and_shear_tolerances": NEAR_SHEAR_CASES,
        "common_target_selections": cases, "empirical_first_stage_160": screens,
        "library_domain_checks": {"negative_origin": negative, "above_library": outside},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
