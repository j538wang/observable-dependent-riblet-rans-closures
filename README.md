# Observable-dependent reduction of two-origin riblet RANS closures

Model-only reproduction materials for the manuscript by Jialin Wang, Fue-Sang
Lien and Eugene Yee. This deposit contains the Python code, fixed-drive SA
inputs, response-library data and reference outputs used for the scalar-slip
feasibility checks, critical-pitch bracket and E1/VO-SA/D model-selection
examples.

## Reproduction

Use Python 3.11 and install the pinned requirements in a separate environment.

    python -m pip install -r requirements.txt

From the repository root, use fresh output paths.

    python scripts/select_cf_riblet_slip_v1.py results/cf_tolerance_revision_20261207_v1/sa_response_library_160.csv --origin 1 --mean-origin 2 --outer .02 --near .40 --shear .05
    python scripts/audit_cf_wall_representation_examples_v1.py --output replay_examples.json
    python scripts/audit_cf_observable_selection_final_v1.py --output replay_pitch
    python scripts/audit_cf_closure_comparison_v1.py --output replay_closure.json
    python scripts/audit_cf_tolerance_revision_v1.py --output replay_library --upper-check replay_closure.json
    python scripts/audit_cf_submission_synthesis_v1.py --model-only --output replay_synthesis
    python scripts/audit_cf_vo_sa_geometry_v1.py --model-only --output replay_vo

The first command yields the empirical inner slip interval
[1.03151, 1.06354] and its suggested midpoint 1.04752.
With --guaranteed-only, it returns undetermined and refers the query to
direct evaluation because empirical allowances lack uniform certification.

| Manuscript result | Archived comparison |
|---|---|
| Supplement S3.2 and Section 5.3, response-library tests | results/cf_observable_selection_final_20261207_v1/decision.json and results/cf_tolerance_revision_20261207_v1/decision_replay.json |
| Sections 5.3 and 5.4, critical pitch and response-law comparison | results/cf_closure_comparison_20261207_v1/closure_comparison.json |
| Section 5.5, geometry-anchored VO-SA and model selection | results/cf_submission_freeze_20261208_v1/vo_sa_geometry.json and results/cf_submission_freeze_20261208_v2/representation_examples.json |

The saved positive SA state supplies the numerical initialisation.
The model-only replay uses no KIT response profiles, experimental
arrays or full OpenFOAM histories. KIT source data are available from
the [dataset DOI](https://doi.org/10.35097/eq2vsp2n00qdmsjf).
The separate pressure-loss data are available from their
[dataset DOI](https://doi.org/10.5445/IR/1000152366).
Source access and reuse are governed by the providers' terms.

SHA256SUMS identifies these materials. Copyright and reuse rights
remain with the respective rights holders.
