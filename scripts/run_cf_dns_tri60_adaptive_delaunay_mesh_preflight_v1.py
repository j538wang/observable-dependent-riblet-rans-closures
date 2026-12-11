"""One source-matched adaptive Delaunay tiny riblet mesh; never solve flow."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import time

from scipy.spatial import Delaunay


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def header(obj: str, cls: str) -> str:
    return ("FoamFile\n{\n    version 2.0;\n    format ascii;\n"
            f"    class {cls};\n    object {obj};\n}}\n")


def write_list(path: Path, cls: str, rows: list[str]) -> None:
    path.write_text(header(path.name, cls) + f"{len(rows)}\n(\n"
                    + "\n".join(rows) + "\n)\n")


def minus(a, b):
    return tuple(x-y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2],
            a[0]*b[1]-a[1]*b[0])


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def center(points, ids):
    return tuple(sum(points[i][q] for i in ids)/len(ids) for q in range(3))


def face_area(face, points):
    p = points[face[0]]
    result = [0., 0., 0.]
    for i in range(1, len(face)-1):
        term = cross(minus(points[face[i]], p), minus(points[face[i+1]], p))
        for q in range(3):
            result[q] += term[q]/2
    return tuple(result)


def wsl_path(path: Path) -> str:
    raw = str(path.resolve())
    if len(raw) < 3 or raw[1:3] != ":\\":
        raise ValueError("WSL case path must be a drive-letter path")
    return "/mnt/"+raw[0].lower()+"/"+raw[3:].replace("\\", "/")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    root, out = a.root.resolve(), a.output.resolve()
    if out.exists() or not out.is_relative_to(root):
        raise ValueError("output must be fresh and within the project")
    cp = root / "inputs/cf_dns_tri60_adaptive_delaunay_mesh_preflight_20261021_v1.json"
    c = json.loads(cp.read_text())
    sp = root / c["source_geometry_contract"]
    if sha(sp) != c["source_geometry_contract_sha256"]:
        raise ValueError("source geometry contract drift")
    source = json.loads(sp.read_text())
    original = root / source["source_design"]
    if sha(original) != source["source_design_sha256"]:
        raise ValueError("source design drift")
    g, src = c["geometry"], source["source_geometry"]
    s, h, H = g["pitch"], g["depth"], g["crest_to_midplane_height"]
    if any(abs(a-b) > 1e-13 for a, b in ((s, src["pitch"]), (h, src["depth"]),
                                           (H, src["crest_to_midplane_height"]))):
        raise ValueError("geometry does not match source")
    out.mkdir()
    rp = out / "execution_result.json"
    result = {"schema": c["schema"], "status": "FAIL_GENERATION_RETAINED",
              "contract_sha256": sha(cp), "source_geometry_sha256": sha(sp),
              "source_design_sha256": sha(original), "no_flow_solver_run": True,
              "scientific_q1_status": "UNQUALIFIED_FAIL_RETAINED"}
    rp.write_text(json.dumps(result, indent=2)+"\n")
    started = time.monotonic()
    try:
        nfloor = g["bottom_segments_per_pitch"]
        step = g["near_wall_vertical_step"]
        zs = [s*i/nfloor for i in range(nfloor+1)]

        def floor(z: float) -> float:
            local = z % s
            return -h + 2*h*min(local, s-local)/s

        nodes: set[tuple[float, float]] = set()

        def add(z, y):
            nodes.add((round(z, 14), round(y, 14)))

        for z in zs:
            base = floor(z)
            add(z, base)
            k = 1
            while base + k*step < g["near_wall_ceiling"] - 1e-12:
                add(z, base+k*step)
                k += 1
            add(z, g["near_wall_ceiling"])
        for y in g["outer_levels"]:
            stride = (g["outer_z_stride_by_height"]["up_to_0p2"] if y <= 0.2
                      else g["outer_z_stride_by_height"]["above_0p2"])
            for i in range(0, nfloor+1, stride):
                add(zs[i], y)
            add(s, y)
        point2 = sorted(nodes)
        if time.monotonic()-started > c["hard_limits"]["max_generation_seconds"]:
            raise TimeoutError("point generation cap")
        tess = Delaunay(point2)
        triangles = []
        for raw in tess.simplices:
            tri = tuple(int(i) for i in raw)
            vertices = [point2[i] for i in tri]
            test = [(sum(z for z, _ in vertices)/3, sum(y for _, y in vertices)/3)]
            for a in range(3):
                z1, y1 = vertices[a]
                z2, y2 = vertices[(a+1)%3]
                for t in (0.25, 0.5, 0.75):
                    test.append(((1-t)*z1+t*z2, (1-t)*y1+t*y2))
            if any(y < floor(z)-1e-10 for z, y in test):
                continue
            triangles.append(tri)
        edges: dict[tuple[int, int], int] = {}
        area = 0.
        for tri in triangles:
            a, b, d = (point2[i] for i in tri)
            signed = (b[0]-a[0])*(d[1]-a[1])-(d[0]-a[0])*(b[1]-a[1])
            area += abs(signed)/2
            for k in range(3):
                edge = tuple(sorted((tri[k], tri[(k+1)%3])))
                edges[edge] = edges.get(edge, 0)+1
        boundary = [edge for edge, count in edges.items() if count == 1]
        floor_edges = []
        bad_boundary = []
        tol = 2e-10
        for a, b in boundary:
            z1, y1 = point2[a]
            z2, y2 = point2[b]
            if abs(y1-floor(z1)) < tol and abs(y2-floor(z2)) < tol:
                floor_edges.append(tuple(sorted((z1, z2))))
            elif (abs(y1-H) < tol and abs(y2-H) < tol) or (
                    abs(z1) < tol and abs(z2) < tol) or (
                    abs(z1-s) < tol and abs(z2-s) < tol):
                pass
            else:
                bad_boundary.append([point2[a], point2[b]])
        exact_floor = [tuple(sorted((zs[i], zs[i+1]))) for i in range(nfloor)]
        missing = [edge for edge in exact_floor if not any(
            abs(edge[0]-found[0]) < tol and abs(edge[1]-found[1]) < tol
            for found in floor_edges)]
        analytic_area = s*(H+h/2)
        area_error = abs(area-analytic_area)/analytic_area
        result["cross_section"] = {
            "points": len(point2), "triangles": len(triangles),
            "floor_edges": len(floor_edges), "missing_floor_edges": missing,
            "bad_boundary_edges": bad_boundary[:8],
            "area": area, "analytic_area": analytic_area,
            "relative_area_error": area_error}
        if (missing or bad_boundary or len(floor_edges) != nfloor or
                area_error > c["gates"]["cross_section_analytic_area_relative_error_max"]):
            result["status"] = "FAIL_CROSS_SECTION_BOUNDARY_RETAINED"
            return
        if time.monotonic()-started > c["hard_limits"]["max_generation_seconds"]:
            raise TimeoutError("cross-section generation cap")

        # Tile the one-pitch unstructured section twice, reusing seam vertices.
        point_yz = []
        point_index = {}
        tiled = []
        for pitch_id in range(g["pitch_count"]):
            local_to_global = {}
            for i, (z, y) in enumerate(point2):
                key = (round(z+pitch_id*s, 14), y)
                if key not in point_index:
                    point_index[key] = len(point_yz)
                    point_yz.append(key)
                local_to_global[i] = point_index[key]
            for tri in triangles:
                tiled.append(tuple(local_to_global[i] for i in tri))
        nx, Lx = g["nx"], g["Lx"]
        predicted = len(tiled)*nx
        if predicted > c["hard_limits"]["max_3d_cells"]:
            raise ValueError(f"cell cap exceeded: {predicted}")
        case = out / "case"
        mesh = case / "constant/polyMesh"
        mesh.mkdir(parents=True)
        system = case / "system"
        system.mkdir()
        (system / "controlDict").write_text(header("controlDict", "dictionary")+
            "application checkMesh;\nstartFrom startTime;\nstartTime 0;\n"
            "stopAt endTime;\nendTime 0;\ndeltaT 1;\nwriteControl timeStep;\n"
            "writeInterval 1;\nrunTimeModifiable false;\n")
        (system / "fvSchemes").write_text(header("fvSchemes", "dictionary")+
            "ddtSchemes { default Euler; }\ngradSchemes { default Gauss linear; }\n"
            "divSchemes { default none; }\nlaplacianSchemes { default Gauss linear corrected; }\n"
            "interpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\n")
        (system / "fvSolution").write_text(header("fvSolution", "dictionary")+"solvers {}\nSIMPLE {}\n")
        points = [(Lx*ix/nx, y, z) for ix in range(nx+1) for z, y in point_yz]
        nsec = len(point_yz)

        def pid(ix, iyz):
            return ix*nsec+iyz

        face_map = {}
        cell_id = 0
        for ix in range(nx):
            for tri in tiled:
                left = [pid(ix, j) for j in tri]
                right = [pid(ix+1, j) for j in tri]
                pc = center(points, left+right)
                candidate = [left, right]
                for e in range(3):
                    k = (e+1)%3
                    candidate.append([left[e], left[k], right[k], right[e]])
                for face in candidate:
                    key = tuple(sorted(face))
                    if key in face_map:
                        if face_map[key]["neighbour"] is not None:
                            raise ValueError("non-manifold face")
                        face_map[key]["neighbour"] = cell_id
                        continue
                    fcenter = center(points, face)
                    if dot(face_area(face, points), minus(fcenter, pc)) <= 0:
                        face = list(reversed(face))
                    face_map[key] = {"vertices": face, "owner": cell_id,
                                     "neighbour": None}
                cell_id += 1
        if cell_id != predicted:
            raise ValueError("cell count changed during assembly")
        patches = {key: [] for key in ("ribletWall", "midplane",
            "periodicX0", "periodicX1", "periodicZ0", "periodicZ1")}
        internals = []
        Z = s*g["pitch_count"]
        for face in face_map.values():
            if face["neighbour"] is not None:
                internals.append(face)
                continue
            xyz = [points[j] for j in face["vertices"]]
            if all(abs(v[0]) < tol for v in xyz):
                name = "periodicX0"
            elif all(abs(v[0]-Lx) < tol for v in xyz):
                name = "periodicX1"
            elif all(abs(v[2]) < tol for v in xyz):
                name = "periodicZ0"
            elif all(abs(v[2]-Z) < tol for v in xyz):
                name = "periodicZ1"
            elif all(abs(v[1]-H) < tol for v in xyz):
                name = "midplane"
            elif all(abs(v[1]-floor(v[2])) < tol for v in xyz):
                name = "ribletWall"
            else:
                raise ValueError(f"unclassified mesh boundary: {xyz}")
            patches[name].append(face)
        internals.sort(key=lambda row: (row["owner"], row["neighbour"]))
        if any(row["owner"] >= row["neighbour"] for row in internals):
            raise ValueError("internal face owner/neighbour ordering")

        def patch_key(row, name):
            x, y, z = center(points, row["vertices"])
            return ((round(z, 11), round(y, 11)) if name.startswith("periodicX")
                    else (round(x, 11), round(y, 11)))

        for name in ("periodicX0", "periodicX1", "periodicZ0", "periodicZ1"):
            patches[name].sort(key=lambda row: patch_key(row, name))
        for a, b, delta in (("periodicX0", "periodicX1", (Lx, 0., 0.)),
                            ("periodicZ0", "periodicZ1", (0., 0., Z))):
            if len(patches[a]) != len(patches[b]):
                raise ValueError(f"cyclic face count mismatch: {a}")
            for pa, pb in zip(patches[a], patches[b]):
                if patch_key(pa, a) != patch_key(pb, b):
                    raise ValueError(f"cyclic face centroid mismatch: {a}")
                mapped = []
                for vertex in pa["vertices"]:
                    expected = tuple(points[vertex][q]+delta[q] for q in range(3))
                    match = [j for j in pb["vertices"] if all(
                        abs(points[j][q]-expected[q]) < tol for q in range(3))]
                    if len(match) != 1:
                        raise ValueError(f"cyclic point mismatch: {a}")
                    mapped.append(match[0])
                pb["vertices"] = mapped[:1]+list(reversed(mapped[1:]))
        order = tuple(patches)
        faces = internals+[entry for name in order for entry in patches[name]]
        write_list(mesh / "points", "vectorField", [
            "("+" ".join(f"{v:.17g}" for v in p)+")" for p in points])
        write_list(mesh / "faces", "faceList", [
            str(len(f["vertices"]))+"("+" ".join(map(str, f["vertices"]))+")" for f in faces])
        write_list(mesh / "owner", "labelList", [str(f["owner"]) for f in faces])
        write_list(mesh / "neighbour", "labelList", [str(f["neighbour"]) for f in internals])
        bdry = header("boundary", "polyBoundaryMesh")+"6\n(\n"
        offset = len(internals)
        for name in order:
            kind = "wall" if name == "ribletWall" else "symmetryPlane" if name == "midplane" else "cyclic"
            block = f"    {name}\n    {{\n        type {kind};\n"
            if kind == "cyclic":
                other = name[:-1]+("1" if name.endswith("0") else "0")
                delta = Lx if name.startswith("periodicX") else Z
                if name.endswith("1"):
                    delta *= -1
                vector = (delta, 0., 0.) if name.startswith("periodicX") else (0., 0., delta)
                block += (f"        neighbourPatch {other};\n"
                          "        transform translational;\n"
                          "        separationVector ("+" ".join(f"{v:.17g}" for v in vector)+");\n")
            block += (f"        nFaces {len(patches[name])};\n"
                      f"        startFace {offset};\n    }}\n")
            bdry += block
            offset += len(patches[name])
        (mesh / "boundary").write_text(bdry+")\n")
        wall_vectors = [face_area(row["vertices"], points) for row in patches["ribletWall"]]
        wall_area = sum(math.sqrt(dot(v, v)) for v in wall_vectors)
        expected_area = 2*g["pitch_count"]*s*Lx
        rel_wall = abs(wall_area-expected_area)/expected_area
        x_normal = sum(abs(v[0]) for v in wall_vectors)
        result["mesh"] = {"cells": cell_id, "points": len(points),
            "faces": len(faces), "wall_area": wall_area,
            "analytic_wall_area": expected_area,
            "wall_area_relative_error": rel_wall,
            "absolute_streamwise_wall_normal_area": x_normal,
            "patch_face_counts": {name: len(rows) for name, rows in patches.items()},
            "top_patch": "symmetryPlane"}
        mesh_bytes = sum(f.stat().st_size for f in mesh.iterdir() if f.is_file())
        result["mesh"]["directory_bytes"] = mesh_bytes
        if (rel_wall > c["gates"]["wall_area_relative_error_max"] or
                x_normal > c["gates"]["absolute_streamwise_wall_normal_area_max"] or
                mesh_bytes > c["hard_limits"]["max_mesh_directory_bytes"]):
            result["status"] = "FAIL_GEOMETRY_OR_SIZE_RETAINED"
            return
        if time.monotonic()-started > c["hard_limits"]["max_generation_seconds"]:
            result["status"] = "FAIL_GENERATION_HARD_CAP_RETAINED"
            return
        result["status"] = "PASS_STATIC_MESH_PRECHECK_ONLY"
        rp.write_text(json.dumps(result, indent=2)+"\n")
        command = ("source /usr/lib/openfoam/openfoam2412/etc/bashrc && "
                   "checkMesh -case "+shlex.quote(wsl_path(case))+" -allGeometry -allTopology")
        start_check = time.monotonic()
        try:
            done = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc", command],
                                  capture_output=True, text=True,
                                  timeout=c["hard_limits"]["max_checkMesh_seconds"], check=False)
            log = done.stdout+done.stderr
            result["checkMesh_returncode"] = done.returncode
            result["checkMesh_timeout"] = False
        except subprocess.TimeoutExpired as error:
            log = ((error.stdout or b"").decode(errors="replace") if isinstance(error.stdout, bytes)
                   else error.stdout or "")
            result["checkMesh_returncode"] = None
            result["checkMesh_timeout"] = True
        (out / "checkMesh.log").write_text(log)
        result["checkMesh_seconds"] = time.monotonic()-start_check
        result["checkMesh_log_sha256"] = sha(out / "checkMesh.log")
        result["mesh_files_sha256"] = {p.name: sha(p) for p in mesh.iterdir() if p.is_file()}
        result["checkMesh_failures"] = [line.strip() for line in log.splitlines()
            if re.search(r"\*\*\*|Failed \d+ mesh checks", line)]
        result["status"] = ("PASS_TINY_MESH_QUALITY_ONLY" if done.returncode == 0 and "Mesh OK." in log
                            else "FAIL_CHECKMESH_RETAINED") if not result["checkMesh_timeout"] else "FAIL_CHECKMESH_HARD_CAP_RETAINED"
    except Exception as error:
        result["error"] = repr(error)
    finally:
        result["total_seconds"] = time.monotonic()-started
        rp.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({key: result.get(key) for key in (
        "status", "cross_section", "mesh", "checkMesh_failures", "error")}, indent=2))


if __name__ == "__main__":
    main()
