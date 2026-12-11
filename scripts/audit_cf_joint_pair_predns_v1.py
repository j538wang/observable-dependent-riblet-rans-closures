"""Freeze common-period model predictions and replay two KIT mechanisms."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from audit_cf_physical_routes_v1 import CONF as OLD_SCREEN, DESIGN, GEO, KIT, NATIVE, NU, PARENT, rms
from kit_source_native_rans_prediction_v1 import mean_profile
from run_cf_scalar_spatial_size_v1 import CONTRACT as SPATIAL, SpatialGrid, donor
from run_cf_third_geometry_de1_extrapolation_v1 import (
    CONTRACT as SA_CONTRACT, ROOT, CoefficientSolver, VortexMode, digest,
    extract_virtual_origins, fv_arm, read, seed_profile,
)

CONTRACT = ROOT / "inputs/cf_joint_pair_predns_v1.json"
OUT = ROOT / "results/cf_joint_pair_predns_v1"


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def sample(arm, y, field):
    faces = np.asarray(arm["y_faces_plus"])
    centers = (faces[:-1] + faces[1:]) / 2
    values = np.asarray(arm["U_plus"])
    if field == "shear":
        values = np.asarray(arm["nu_t_plus"]) * np.gradient(values, centers, edge_order=2)
    return np.interp(y, centers, values)


def evaluate(solve, n, slip, origin, offset, **settings):
    arm = solve(n, slip, origin, offset, **settings)
    if not arm["qualified"]:
        raise ValueError(f"SA arm failed: n={n}, slip={slip}, origin={origin}, residual={arm['max_SA_residual']}")
    return arm


def origins(coeff, pitch, force, mode):
    fit = extract_virtual_origins(coeff, pitch, order=2, mode=mode, fit_height=5., fit_points=161)
    keep = ("l_U_plus", "l_T_plus", "l_U_minus_l_T_plus", "fit_residual_joint", "l_v_plus", "l_w_plus")
    return {**{k: fit[k] for k in keep if k in fit},
            "pressure_offset_plus": -force * pitch**2 * coeff["h2_px"]}


def get_cell(out, name, n, h):
    path = out / f"cell_{name}_{n}_{h:g}.json"
    run = subprocess.run([sys.executable, __file__, "--cell", name, str(n), str(h), str(path)],
                         capture_output=True, text=True,
                         timeout=read(CONTRACT)["cell_timeout_seconds"])
    if run.returncode:
        raise ValueError(f"Cell execution failed: {name}/{n}/{h}: {run.stderr}")
    return read(path)


def paired(cfg, channel, solve, out):
    parent = ROOT / cfg["parent_design"]
    design = read(parent)["common_span_design_only"]
    width = design["Lz_plus"]
    assessment = cfg["origin_assessment"]
    h = cfg["cell_height_periods"]
    force, height = channel["driving_force_plus"], channel["height_plus"]
    near = np.arange(cfg["near_y_inclusive"][0], cfg["near_y_inclusive"][1]+1, dtype=float)
    outer = np.arange(cfg["outer_y_inclusive"][0], cfg["outer_y_inclusive"][1]+1, dtype=float)
    modes = [VortexMode(spanwise_to_wall_normal_ratio=a) for a in assessment["amplitude_ratio_sensitivity"]]
    geometries = []
    for item in design["arms"]:
        name, periods = item["geometry"], item["periods"]
        pitch = width / periods
        depth = pitch / 2
        taper = math.tan(math.radians(45 if name == "triangular90" else 75))
        toe = depth / taper
        floor = max(0., pitch-2*toe)
        coords = [[0., 0.], [toe, -depth], [pitch-toe, -depth], [pitch, 0.]]
        if name == "triangular90":
            coords = [[0., 0.], [pitch/2, -depth], [pitch, 0.]]
        area = depth*(pitch+floor)/2
        cases = [(n, h) for n in cfg["cell_grids"]] + [tuple(cfg["height_check"])]
        responses = {}
        for n, height_periods in cases:
            coeff = get_cell(out, name, n, height_periods)
            responses[f"{n}/{height_periods:g}"] = {"coefficients": coeff,
                "origin": origins(coeff, pitch, force, VortexMode())}
        coarse, fine, tall = responses.values()
        fields = ("l_U_plus", "l_T_plus")
        changes = {k: max(abs(fine["origin"][k]-coarse["origin"][k]),
                          abs(tall["origin"][k]-coarse["origin"][k]))
                   for k in (*fields, "pressure_offset_plus")}
        geometries.append({"name": name, "periods": periods, "pitch_plus": pitch,
            "tip_angle_degrees": 90 if name == "triangular90" else 30, "vertices_plus": coords,
            "depth_plus": depth, "floor_plus": floor, "groove_area_plus2": area,
            "hydraulic_length_plus": math.sqrt(area), "relative_plan_force": 1+area/pitch/height,
            "relative_crest_force": 1.,
            "cell_responses": responses, "origin": fine["origin"], "grid_or_height_max_change": changes,
            "mode_sensitivity": [origins(fine["coefficients"], pitch, force, m) for m in modes]})
        write(out/f"geometry_{name}.json", geometries[-1])
    predictions = {}
    for n in cfg["sa_grids"]:
        smooth = evaluate(solve,n,0.,0.,0.)
        arms = []
        for g in geometries:
            o = g["origin"]
            d = evaluate(solve,n,o["l_U_plus"],o["l_T_plus"],o["pressure_offset_plus"])
            e = evaluate(solve,n,o["l_U_minus_l_T_plus"],0.,o["pressure_offset_plus"])
            gap = float(np.mean(sample(d,outer,"velocity")-sample(e,outer,"velocity")))
            es = evaluate(solve,n,e["l_u_plus"]+gap/(force*height),0.,o["pressure_offset_plus"])
            arms.append({"D":d,"E1":e,"E1star":es,
                         "outer_match_residual": float(np.mean(sample(d,outer,"velocity")-sample(es,outer,"velocity")))})
        signed = {a:{field:(sample(arms[0][a],y,field)-sample(arms[1][a],y,field)).tolist()
                  for field,y in (("velocity",outer),("shear",near))}
                  for a in ("D","E1","E1star")}
        predictions[str(n)] = {"arms":arms,"smooth":smooth,"signed_A_minus_B":signed,
            "outer_shift": [{a:float(np.mean(sample(smooth,outer,"velocity")-sample(arm[a],outer,"velocity")))
                       for a in ("D","E1","E1star")} for arm in arms],
            "shear_rms":{key:rms(v["shear"]) for key,v in signed.items()}}
    lo,hi = predictions.values()
    p_lo,p_hi = (np.asarray(q["signed_A_minus_B"]["D"]["shear"]) for q in (lo,hi))
    net_gap = abs(geometries[0]["origin"]["l_U_minus_l_T_plus"]-geometries[1]["origin"]["l_U_minus_l_T_plus"])
    delta = rms(p_hi-p_lo)
    cosine = float(p_hi@p_lo/(np.linalg.norm(p_hi)*np.linalg.norm(p_lo)))
    gates = cfg["numerical_prediction"]
    grid_gates = {"signed_grid_drift":delta/rms(p_hi)<=gates["maximum_signed_shear_relative_rms_change"],
        "signed_grid_cosine":cosine>=gates["minimum_signed_shear_cosine"],
        "scalar_shear":max(q["shear_rms"][a] for q in (lo,hi) for a in ("E1","E1star"))<=gates["maximum_scalar_shear_rms_plus"],
        "outer_match":max(abs(a["outer_match_residual"]) for q in (lo,hi) for a in q["arms"])<=gates["maximum_outer_match_error_plus"]}
    cell_ok = all(max(g["grid_or_height_max_change"][k] for k in fields)<=assessment["maximum_lU_lT_grid_or_height_change_plus"]
        and g["grid_or_height_max_change"]["pressure_offset_plus"]<=assessment["maximum_pressure_offset_grid_or_height_change_plus"]
        and max(r["origin"]["fit_residual_joint"] for r in g["cell_responses"].values())<=assessment["maximum_joint_fit_residual"]
        for g in geometries)
    # Propagate the cell-grid change through the full D model on the same SA grid.
    sensitivity = {}
    for key in geometries[0]["cell_responses"]:
        states = []
        for g in geometries:
            o = g["cell_responses"][key]["origin"]
            states.append(evaluate(solve,cfg["sa_grids"][-1],o["l_U_plus"],o["l_T_plus"],o["pressure_offset_plus"]))
        p = np.subtract(*(sample(x,near,"shear") for x in states))
        sensitivity[key] = {"signed_shear":p.tolist(),"rms":rms(p),"difference_from_production_rms":rms(p-p_hi)}
    # Cell counts are work estimates for a half channel, not allocated resources.
    mesh = cfg["mesh_planning_only"]
    floor = min(g["floor_plus"] for g in geometries if g["floor_plus"]>0)
    stream = max(3*width,1000.)
    counts = []
    for dx,ns,dy,ny in zip(mesh["streamwise_dx_plus_levels"],mesh["nodes_per_trapezoid_floor_levels"],
            mesh["crest_first_dy_plus_levels"],mesh["normal_cells_above_crest_half_channel_levels"]):
        nz = math.ceil(width/(floor/ns))
        nx = math.ceil(stream/dx)
        # Graded groove rows must be checked against actual mesh quality later.
        groove = math.ceil(max(g["depth_plus"] for g in geometries)/(2*dy))
        cells = nx*nz*(ny+groove)
        counts.append({"Nx":nx,"Nz_uniform_floor_bound":nz,"Ny_crest_plus_groove":ny+groove,
            "cells_upper_working_estimate":cells,"five_float64_fields_GiB":40*cells/2**30})
    numerical_ok=all(grid_gates.values()) and cell_ok
    net_ok=net_gap<=cfg["maximum_recomputed_net_mismatch_plus"]
    return {"status": "PASS_MODEL_ONLY_NO_DNS" if numerical_ok and net_ok else "FAIL_RETAINED_PAIR_QUALIFICATION",
        "numerical_qualification":{"sa":grid_gates,"cell":cell_ok,"geometry_net_match":net_ok},
        "net_gap":net_gap,"origin_gap":abs(geometries[0]["origin"]["l_T_plus"]-geometries[1]["origin"]["l_T_plus"]),
        "channel":channel,"width_plus":width,"geometry_source_sha256":digest(parent),"geometries":geometries,
        "near_y":near.tolist(),"outer_y":outer.tolist(),"predictions":predictions,
        "signed_grid_drift_rms":delta,"signed_grid_cosine":cosine,"cell_propagation":sensitivity,
        "projection_threshold_plus":rms(p_hi)/2,"release_DNS":False,
        "planning":{"Lx_plus":stream,"critical_height_bracket":[0.3*width,0.4*width],
                    "mesh_counts":counts,"width_level_two_cells_approx_factor":4.}}


def kit(cfg, solve, out):
    ufile=KIT/"internal_derived_profiles.npz"
    if digest(ufile)!=read(KIT/"dns_result.json")["internal_derived_profiles_sha256"]:
        raise ValueError("Protected KIT profile hash mismatch")
    fields=read(NATIVE)
    if fields["original_D_joint_accuracy"]!="FAIL_MODEL_DNS_0P2_RETAINED":
        raise ValueError("Original KIT failure changed")
    design,geom=read(DESIGN)["geometry"],read(GEO)["cases"]
    parent=read(ROOT/"results/cf_physical_routes_screen_v4/kit.json")
    native=mean_profile(ROOT/"results/cf_kit_smooth_sa_multix/clean_extract_20261018_v1/parent/cases/sa_160",
                        160,1.,0.,110000)
    result={}
    signed={}
    with np.load(ufile,allow_pickle=False) as d:
        z=d["smooth_z"]/NU
        e_s=np.interp(z,native["z"]/NU,native["U"])-d["smooth_U"]
        for role,name in (("tri_60_straight_lg10","triangular"),("tra_30_straight_lg10","trapezoidal")):
            spec=design[role]
            crest=geom[role]["crest"]
            result[name]={}
            for arm in ("D_dual_origin","E1_pressure_aware_net"):
                old=fields["results"][role]["arms"][arm]["grid_160"]
                model=mean_profile(ROOT/old["case"],160,spec["crest_to_midplane_height"],crest,old["iteration"])
                if any(model[k+"_sha256"]!=old["profile"]["field_hashes"][k] for k in ("U","nut")):
                    raise ValueError("Protected model field hash mismatch")
                e_r=np.interp(z,model["z"]/NU,model["U"])-np.interp(z,d[name+"_z"]/NU,d[name+"_U"])
                bands={}
                for a,b in read(OLD_SCREEN)["kit_common_nominal_z_plus_bands"]:
                    idx=(a<=z)&(z<b)
                    s,r=e_s[idx],e_r[idx]
                    cross=float(np.mean(r*s))
                    R,S,delta=rms(r),rms(s),rms(r-s)
                    if abs(delta**2-(R**2+S**2-2*cross))>1e-12:
                        raise ValueError("Error identity failed")
                    bands[f"{a}-{b}"]={"inner_product":cross,"cosine":cross/(R*S),
                        "absolute_smooth_rms":S,"absolute_textured_rms":R,"increment_rms":delta}
                    signed[f"{name}/{arm}/{a}-{b}"]={"z_plus":z[idx].tolist(),
                        "smooth_error":s.tolist(),"textured_error":r.tolist(),"increment_error":(r-s).tolist()}
                result[name][arm]=bands
        role="tri_60_straight_lg10"
        spec=design[role]
        height=spec["crest_to_midplane_height"]/NU
        y=np.arange(5.,31.)
        rough=np.interp(y+geom[role]["crest"]/NU,d["triangular_z"]/NU,-d["triangular_uw"])
        smooth=-d["smooth_uw"].copy()
    write(out/"kit_protected_signed.json",signed)
    bands=[(a<=y)&(y<=b) for a,b in cfg["diagnostic_kit_scan"]["fit_bands_inclusive"]]
    def errors(values):
        return [rms((values-rough)[idx]) for idx in bands]
    origin=parent["triangular"]["B_shift"]["origin"]
    lo,hi=cfg["diagnostic_kit_scan"]["range_plus"]
    offsets=np.linspace(lo,hi,round((hi-lo)/cfg["diagnostic_kit_scan"]["step_plus"])+1)
    scan={}
    for n in cfg["sa_grids"]:
        ref=parent["triangular"]["B_origin_arms"][str(n)]["E1star"]
        benchmark=[ref["RMS_fit"],ref["RMS_outside_fit"]]
        rows=[]
        for ell in offsets:
            d=evaluate(solve,n,spec["lU"]/NU,float(ell),spec["constant_order2_wall_forcing"],height_plus=height)
            rows.append({"ell_T":ell,"rms":errors(sample(d,y,"shear"))})
        rho=1+origin/height
        SA=evaluate(solve,n,0.,0.,0.,height_plus=height+origin)
        shifted=evaluate(solve,n,spec["lU"]/NU,origin,spec["constant_order2_wall_forcing"],height_plus=height)
        # Fixed crest scaling for SA; for the single available DNS Re,
        # re-use its inner profile shape with the effective friction change.
        dns_shift=rho*np.interp((y+origin)*math.sqrt(rho),z,smooth)
        sa_shift=sample(SA,y+origin,"shear")
        simple_shift=np.interp(y+origin,z,smooth)
        stress=sample(shifted,y,"shear")
        scan[str(n)]={"rows":rows,"diagnostic_benchmark_E1star":benchmark,
            "simultaneous_better_offsets":[r["ell_T"] for r in rows if all(np.array(r["rms"])<benchmark)],
            "minima": [min(rows,key=lambda r:r["rms"][i]) for i in range(2)],
            "oracle_origin_plus":origin,"effective_to_crest_shear_scale":rho,
            "oracle_rms":{"simple_DNS_shift":errors(simple_shift), "same_drive_DNS_shape_transfer":errors(dns_shift),
                        "same_drive_smooth_SA_shift":errors(sa_shift),"complete_shifted_SA":errors(stress)},
            "SA_total_stress_error":float(np.max(abs(NU*(height+origin-(y+origin))-NU*(height-y))))}
    return {"A_velocity_error":result,"B_triangle_scan":scan,"protected_input_sha256":digest(ufile)}


def control(cfg, sa):
    c=read(SPATIAL)
    baseline=read(ROOT/"results/cf_physical_routes_screen_v4/E_transition.json")
    arrays={}
    for n,dx in read(OLD_SCREEN)["transition_grids"]:
        g=SpatialGrid(c["spatial"],sa,donor(c),(n,dx))
        _,ref=g.march(0,32,g.inlet,0.,0.,False,time.monotonic()+60)
        station=ref["stations"]
        arrays[str(n)]={"smooth":station,"residual":{},"maxima":ref["maxima"]}
        for tag in ("D","E1star"):
            arrays[str(n)]["residual"][tag]={k:{q:v[q]-station[k][q]
                for q in ("H12","tau_wall_plus")} for k,v in baseline[str(n)][tag+"_smooth"]["stations"].items()}
    return {"status":"MODEL_ONLY_REFERENCE_NO_RECOVERY_LENGTH_SCORED","all_smooth_controls":arrays}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--section",choices=("pair","kit","control"))
    parser.add_argument("--cell",nargs=4)
    args=parser.parse_args()
    if args.cell:
        name,n,h,path=args.cell
        write(Path(path), CoefficientSolver(name,int(n),float(h)).compute())
    else:
        cfg=read(CONTRACT)
        spec=read(SA_CONTRACT)
        channel=spec["channel"]
        seed=seed_profile(channel)
        sa=read(ROOT/channel["SA_coefficients_source"])["sa_coefficients"]
        def solve(n, b, o, cp, **kw):
            return fv_arm({**channel,**kw},spec["caps_and_numerical_gates"],n,b,o,cp,seed,sa)
        args.output.mkdir(parents=True,exist_ok=True)
        targets={"pair":lambda:paired(cfg,channel,solve,args.output),"kit":lambda:kit(cfg,solve,args.output),
                 "control":lambda:control(cfg,sa)}
        for section in (args.section,) if args.section else targets:
            path=args.output/(section+".json")
            if path.exists():
                raise FileExistsError(path)
            try:
                record=targets[section]()
            except (ValueError, KeyError, OSError, subprocess.TimeoutExpired, TimeoutError) as error:
                write(path,{"status":"FAIL_RETAINED_DIAGNOSTIC_EXECUTION","reason":str(error)})
                raise
            write(path,record)
            print(section,record.get("status","COMPLETE"),flush=True)
