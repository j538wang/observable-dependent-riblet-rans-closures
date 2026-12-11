"""Independently regenerate the two frozen 75-degree cell cases."""

import argparse
from copy import deepcopy
from pathlib import Path
import subprocess
import sys

from audit_cf_sa_response_library_v1 import ROOT, SA_CONTRACT, digest, read, write
from run_cf_third_geometry_de1_extrapolation_v1 import cell_stage


CONTRACT = ROOT / "inputs/cf_observable_selection_final_20261207_v1.json"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pitch", type=float)
    cli.add_argument("output", type=Path)
    cli.add_argument("--worker", action="store_true")
    args = cli.parse_args()
    spec = read(CONTRACT)
    if args.pitch not in spec["critical_pitches_plus"] or args.output.exists():
        raise ValueError("Only the two frozen, unrecorded pitches may run")
    if args.worker:
        case = deepcopy(read(SA_CONTRACT))
        case["geometry"]["period_plus"] = args.pitch
        result = {"pitch":args.pitch,"contract_sha256":digest(CONTRACT),"inherited_sha256":digest(SA_CONTRACT)}
        try:
            passed = cell_stage(case, result)
            result["status"] = "PASS_CELL_ONLY" if passed else "FAIL_CELL_RETAINED"
        except Exception as exc:
            result["status"], result["error"] = "FAIL_CELL_RETAINED", repr(exc)
        write(args.output,result)
        return
    try:
        subprocess.run([sys.executable,__file__,str(args.pitch),str(args.output),"--worker"],
                       check=True,timeout=spec["cell_cap_seconds_per_pitch"])
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
        if not args.output.exists():
            write(args.output,{"pitch":args.pitch,"status":"FAIL_CELL_RETAINED","error":repr(exc)})


if __name__ == "__main__":
    main()
