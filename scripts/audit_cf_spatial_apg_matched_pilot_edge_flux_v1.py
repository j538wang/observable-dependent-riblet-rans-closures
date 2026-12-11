"""Read-only native-face APG edge-flux audit on the matched pilot mesh pair."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from run_cf_dns_tri60_adaptive_delaunay_mesh_preflight_v1 import face_area


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def items(path: Path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip() == '(':
                break
        else:
            raise ValueError('missing OpenFOAM list opener: ' + str(path))
        for line in stream:
            stripped = line.strip()
            if stripped == ')':
                return
            if stripped:
                yield stripped
        raise ValueError('missing OpenFOAM list closer: ' + str(path))


def floor(z: float, kind: str, g: dict) -> float:
    if kind == 'smooth':
        return g['smooth_wall_y']
    local = z % g['pitch']
    return -g['depth'] + 2*g['depth']*min(local,g['pitch']-local)/g['pitch']


def F(distance: float, lam: float) -> float:
    if distance < -1e-11:
        raise ValueError('face centre below physical wall')
    d = max(distance, 0.)
    return d + lam*math.expm1(-d/lam)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if output.exists() or not output.is_relative_to(root):
        raise ValueError('Fresh project-contained audit output required')
    cp = root/'inputs/cf_spatial_apg_matched_pilot_edge_flux_20261104_v1.json'
    c = json.loads(cp.read_text(encoding='utf-8'))
    if c['status'] != 'AUTHORIZED_READ_ONLY_MATCHED_PILOT_EDGE_FLUX_ONLY':
        raise ValueError('Unreleased edge-flux audit')
    protected = {}
    for key in ('protected_edge_contract','protected_riblet_replay','protected_smooth_replay'):
        path = root/c[key]
        if sha(path) != c[key+'_sha256']:
            raise ValueError('protected source hash drift: '+key)
        protected[key] = json.loads(path.read_text(encoding='utf-8'))
    edge = protected['protected_edge_contract']
    if c['frozen_gates'] != edge['frozen_gates']:
        raise ValueError('original pressure/flux gates altered')
    flow, gates, g = edge['flow'], c['frozen_gates'], c['geometry']
    if (g['Lx'] != 0.085 or g['Lz'] != 0.075 or g['H'] != 2.8
            or flow['U0'] != 1. or flow['deceleration_slope_kappa'] != 0.02
            or flow['profile_length_lambda'] != 0.01):
        raise ValueError('matched pilot geometry or edge history drift')
    reports = {}
    report = {'schema':c['schema'],'status':'FAIL_MATCHED_PILOT_EDGE_FLUX_RETAINED',
              'contract_sha256':sha(cp),
              'protected_source_sha256':{key:sha(root/c[key]) for key in protected},
              'arms':reports,'no_flow_solver_run':True,'turbulent_DNS_qualified':False,
              'physical_D_over_E1_advantage':'NOT_ESTABLISHED',
              'scientific_q1_status':'UNQUALIFIED_FAIL_RETAINED'}
    try:
        for kind in ('riblet','smooth'):
            case = root/c['cases'][kind]
            mesh = case/'constant/polyMesh'
            if not case.is_relative_to(root/'work'):
                raise ValueError('unscoped mesh input')
            replay = protected['protected_'+kind+'_replay']
            expected_status = ('PASS_COMBINED_MESH_REPLAY_ONLY'
                               if kind=='riblet' else
                               'PASS_MATCHED_MESH_REPLAY_ONLY')
            if replay['status'] != expected_status:
                raise ValueError('mesh replay qualification drift: '+kind)
            source_result_path = (case.parent/'execution_result.json' if kind=='smooth'
                                  else case.parent.parent/'execution_result.json')
            source_result_hash = c['protected_'+kind+'_result_sha256']
            if sha(source_result_path) != source_result_hash:
                raise ValueError('source result hash drift: '+kind)
            source_result = json.loads(source_result_path.read_text(encoding='utf-8'))
            mesh_hashes = {name:sha(mesh/name) for name in ('points','faces','owner','neighbour','boundary')}
            expected_mesh_hashes = (source_result['mesh']['mesh_hashes'] if kind=='smooth'
                                    else source_result['arms']['lower_0p40']['mesh']['mesh_hashes'])
            if mesh_hashes != expected_mesh_hashes:
                raise ValueError('mesh member hash drift: '+kind)
            if sum((mesh/name).stat().st_size for name in mesh_hashes) > c['hard_limits']['maximum_mesh_bytes_per_arm']:
                raise ValueError('mesh byte cap: '+kind)
            pts = [tuple(float(v) for v in line.strip('()').split()) for line in items(mesh/'points')]
            boundary = (mesh/'boundary').read_text(encoding='utf-8')
            names = ('ribletWall',
                     'topOpen','inlet','outlet','periodicZ0','periodicZ1')
            patches = {}
            for name in names:
                found = re.search(r'\b'+name+r'\s*\{([^}]+)\}',boundary)
                if not found:
                    raise ValueError('missing patch '+name)
                block = found.group(1)
                nfaces = re.search(r'\bnFaces\s+(\d+)\s*;',block)
                start = re.search(r'\bstartFace\s+(\d+)\s*;',block)
                if not nfaces or not start:
                    raise ValueError('invalid patch '+name)
                patches[name]=(int(start.group(1)),int(nfaces.group(1)))
            patch_end = max(start+count for start,count in patches.values())
            totals = {name:[] for name in names}
            fcount=0
            for line in items(mesh/'faces'):
                if fcount >= min(start for start,_ in patches.values()):
                    selected = next((name for name,(start,count) in patches.items()
                                     if start<=fcount<start+count),None)
                    if selected:
                        face_match=re.fullmatch(r'(\d+)\(([^)]*)\)',line)
                        if not face_match:
                            raise ValueError('invalid native boundary face')
                        vertex=[int(v) for v in face_match.group(2).split()]
                        if len(vertex)!=int(face_match.group(1)):
                            raise ValueError('native face vertex-count drift')
                        x,y,z=(math.fsum(pts[i][a] for i in vertex)/len(vertex)
                                 for a in range(3))
                        d=y-floor(z,kind,g)
                        U=((flow['U0']-flow['deceleration_slope_kappa']*x)
                           *(-math.expm1(-max(d,0.)/flow['profile_length_lambda'])),
                           flow['deceleration_slope_kappa']*F(d,flow['profile_length_lambda']),0.)
                        area=face_area(vertex,pts)
                        totals[selected].append(math.fsum(U[a]*area[a] for a in range(3)))
                fcount+=1
            if fcount!=patch_end or any(len(totals[n])!=patches[n][1] for n in names):
                raise ValueError('native boundary face coverage drift: '+kind)
            native={name:math.fsum(values) for name,values in totals.items()}
            lam=flow['profile_length_lambda'];kappa=flow['deceleration_slope_kappa'];u0=flow['U0']
            if kind=='smooth':
                I=g['Lz']*F(g['H']-g['smooth_wall_y'],lam)
            else:
                H=g['H'];h=g['depth']
                I=g['Lz']*(H+h/2-lam+lam*lam/h*(math.exp(-H/lam)-math.exp(-(H+h)/lam)))
            expected={'inlet':-u0*I,'outlet':(u0-kappa*g['Lx'])*I,'topOpen':kappa*g['Lx']*I}
            rel={name:abs(native[name]-expected[name])/abs(expected[name]) for name in expected}
            net=math.fsum(native.values())
            rise=u0*kappa*g['Lx']-0.5*(kappa*g['Lx'])**2
            checks={
                'wall_no_flux':abs(native[names[0]])<gates['absolute_wall_flux_below'],
                'spanwise_no_flux':max(abs(native['periodicZ0']),abs(native['periodicZ1']))<gates['absolute_spanwise_flux_below'],
                'global_flux':abs(net)/expected['topOpen']<gates['relative_global_boundary_flux_defect_below'],
                'top_quadrature':rel['topOpen']<gates['relative_top_flux_quadrature_error_below'],
                'inlet_quadrature':rel['inlet']<gates['relative_inlet_flux_quadrature_error_below'],
                'positive_top_flux_and_apg':native['topOpen']>0 and rise>0,
            }
            reports[kind]={
                'status':'PASS_EDGE_FLUX_ARM_ONLY' if all(checks.values()) else 'FAIL_EDGE_FLUX_ARM_RETAINED',
                'mesh_sha256':mesh_hashes,'native_patch_fluxes':native,
                'analytic_patch_fluxes':expected,'relative_quadrature_error':rel,
                'net_native_boundary_flux':net,'net_defect_over_top_flux':abs(net)/expected['topOpen'],
                'analytic_edge_pressure_rise':rise,'checks':checks,
            }
        report['same_edge_pressure_history']=(abs(reports['riblet']['analytic_edge_pressure_rise']
                                                 -reports['smooth']['analytic_edge_pressure_rise'])<1e-15)
        report['total_cells']=84590+74030
        if report['total_cells']>c['hard_limits']['maximum_total_cells']:
            raise ValueError('total cell cap')
        if report['same_edge_pressure_history'] and all(
                arm['status']=='PASS_EDGE_FLUX_ARM_ONLY' for arm in reports.values()):
            report['status']='PASS_MATCHED_PILOT_EDGE_FLUX_DESIGN_ONLY'
    except Exception as exc:
        report['error']=repr(exc)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'error':report.get('error')},sort_keys=True))
    return 0 if report['status']=='PASS_MATCHED_PILOT_EDGE_FLUX_DESIGN_ONLY' else 1


if __name__=='__main__':
    raise SystemExit(main())
