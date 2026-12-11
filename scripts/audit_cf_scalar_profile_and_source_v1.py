"""Replay saved SA profiles and bound the effect of a constant velocity shift."""

import argparse
import math
import re
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

from kit_source_native_rans_prediction_v1 import mean_profile
from run_cf_non_equilibrium_frozen_viscosity_screen_v1 import mesh, sha256
from run_cf_third_geometry_de1_extrapolation_v1 import CONTRACT, ROOT, fv_arm, read, seed_profile


PREVIOUS = ROOT / 'results/cf_scalar_reduction_revision_20261201_v2/result.json'
THIRD = ROOT / 'results/cf_third_geometry_de1_extrapolation_20261130_v1/sa.json'
KIT = ROOT / 'results/cf_kit_net_slip_discriminant_v1/analysis_v1.json'
DESIGN = ROOT / 'data/cf_kit_invariant_order2_sa_design_20261018_v1.json'
INTEGRAL = ROOT / 'results/cf_kit_net_slip_discriminant_v1/b_e1_d_integrated_shear_v1.json'
ARMS = {'D': 'D_dual_origin', 'E1': 'E1_pressure_aware_net'}
FREQ = (0.0, 0.1, 1.0, 5.0)


def native_profiles(analysis, shape, geometry, n):
    height = geometry['crest_to_midplane_height']
    data = {}
    for arm, name in ARMS.items():
        source = analysis['results'][shape]['arms'][name][f'grid_{n}']
        case = ROOT / source['case']
        p = mean_profile(case, n, height, 0.0, source['iteration'])
        for field in ('U', 'nut'):
            if p[field+'_sha256'] != source['profile']['field_hashes'][field]:
                raise ValueError(f'{shape}/{arm}/{n}: {field} hash mismatch')
        nut = (case / str(source['iteration']) / 'nut').read_text(encoding='utf-8')
        match = re.search(r'\bwalls\s*\{[^}]*\bvalue\s+uniform\s+(\S+)\s*;', nut)
        if not match:
            raise ValueError('Expected a scalar uniform wall trace')
        p['nut_wall'] = float(match[1])
        data[arm] = p
    return data


def static_gap(y, d, e, dnut, enut, band_integral):
    error = d-e
    interval = np.r_[5., y[(y>5)&(y<30)], 30.]
    residual = np.interp(interval, y, error)
    width = np.diff(interval)
    mean = float(np.dot(width, (residual[:-1]+residual[1:])/2)/25)
    a, b = (residual-mean)[:-1], (residual-mean)[1:]
    best_l2 = math.sqrt(float(np.dot(width, (a*a+a*b+b*b)/3)/25))
    half_range = float((residual.max()-residual.min())/2)
    overlap = np.maximum(0, np.minimum(y[1:],30)-np.maximum(y[:-1],5))
    grad_d = np.diff(d)/np.diff(y)
    grad_e = np.diff(e)/np.diff(y)
    # Reconstruct modelled shear and the total-stress defect per segment.
    # For these geometrically graded centres the face is a weighted point.
    weights = 1/(1+40**(1/(len(y)-1)))
    d_face = dnut[:-1]*(1-weights)+dnut[1:]*weights
    e_face = enut[:-1]*(1-weights)+enut[1:]*weights
    source_term = float(overlap @ (d_face*grad_d-e_face*grad_e))
    defect = float(overlap @ ((1+d_face)*grad_d-(1+e_face)*grad_e))
    endpoint_drop = float(residual[0]-residual[-1])
    if abs(endpoint_drop - (source_term-defect)) > 2e-12 or half_range+1e-12 < abs(endpoint_drop)/2:
        raise ValueError('Discrete stress identity or endpoint bound failed')
    return {'sampled_integral':band_integral,'endpoint_drop':endpoint_drop,
            'endpoint_bound':abs(endpoint_drop)/2,'optimal_l2_rms':best_l2,
            'optimal_linf':half_range,'best_mean_shift':mean,
            'face_shear_integral':source_term,'face_total_stress_difference_integral':defect,
            'sampled_shear_minus_drop':band_integral-endpoint_drop}


def harmonic(geometry, nu, n, p, slip, omega_nd, anchored):
    height = geometry['crest_to_midplane_height']
    widths, y = mesh(height, n)
    omega = omega_nd * math.sqrt(height) / height
    ay = np.interp(y,p['z'],p['nut'])+nu
    if anchored:
        wall_a=nu+p['nut_wall']
        ay=np.interp(y,np.r_[0,p['z']],np.r_[p['nut_wall'],p['nut']])+nu
        # The first harmonic centre lies before the first source centre.
        if not y[0]<p['z'][0]:
            raise ValueError('Wall half-cell crosses an interpolation knot')
        ratio=(ay[0]-wall_a)/wall_a
        resistance=y[0]/wall_a*(np.log1p(ratio)/ratio if ratio else 1.)
        wall=1/(resistance+slip/wall_a)
        slope=height/wall_a
    else:
        wall=ay[0]/(y[0]+slip)
        slope=height/ay[0]
    diff=2*ay[:-1]*ay[1:]/(ay[:-1]+ay[1:])/np.diff(y)
    right=diff/widths[:-1]
    left=diff/widths[1:]
    matrix=np.zeros((3,n),complex)
    matrix[0,1:]=-right
    matrix[2,:-1]=-left
    matrix[1,:]=1j*omega
    matrix[1,:-1]+=right
    matrix[1,1:]+=left
    matrix[1,0]+=wall/widths[0]
    rhs=np.ones(n,complex)
    rhs[0]+=wall*geometry['constant_order2_wall_forcing']/widths[0]
    u=solve_banded((1,1),matrix,rhs)
    residual=matrix[1,:]*u-rhs
    residual[:-1]-=right*u[1:]
    residual[1:]-=left*u[:-1]
    if max(abs(residual))>1e-8:
        raise ValueError('Harmonic residual exceeds existing numerical gate')
    return complex(widths@u/height),slope


def transfer(geo,nut,nu,resolution,anchored):
    def solve(arm, b, freq):
        return harmonic(geo,nu,resolution,nut[arm],b,freq,anchored)
    bd=geo['lU']
    b0=bd-geo['lT']
    d0,_=solve('D',bd,0.)
    e0,slope=solve('E1',b0,0.)
    best=b0+(d0-e0).real/slope
    if best<=0:
        raise ValueError('Static bulk match is inadmissible')
    ed,_=solve('E1',best,0.)
    if abs(d0-ed)/abs(d0)>1e-10:
        raise ValueError('Static bulk match failed')
    values={}
    for f in FREQ[1:]:
        d=solve('D',bd,f)[0]/d0
        e=solve('E1',best,f)[0]/ed
        values[str(f)]={'D':[d.real,d.imag],'E1star':[e.real,e.imag],
                         'relative_complex_gap':abs(d-e)/max(abs(d),abs(e)),
                         'relative_gain_gap':abs(abs(d)-abs(e))/max(abs(d),abs(e)),
                         'phase_D_minus_E1star_degrees':math.degrees(np.angle(d/e))}
    return {'b_star':best,'static_match_relative':abs(d0-ed)/abs(d0),'frequencies':values}


def run():
    design, analysis, archived, previous, interval = map(read,(DESIGN,KIT,THIRD,PREVIOUS,INTEGRAL))
    if analysis['original_D_joint_accuracy']!='FAIL_MODEL_DNS_0P2_RETAINED' or not archived['status'].startswith('FAIL'):
        raise ValueError('Missing retained original evidence')
    nu=design['physics']['nu']
    result={'input_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in (DESIGN,KIT,THIRD,PREVIOUS,INTEGRAL,CONTRACT)},
            'static':{},'harmonic':{},'physical_accuracy':'NOT_ESTABLISHED'}
    for shape, geo in design['geometry'].items():
        if shape not in analysis['results']:
            continue
        static={}
        transfer_grid={}
        for n in (80,160):
            p=native_profiles(analysis, shape, geo, n)
            d,e=p['D'],p['E1']
            u_tau=math.sqrt(geo['crest_to_midplane_height'])
            shear=[np.interp(np.arange(5.,31.),a['z']*u_tau/nu,-a['uw']/u_tau**2) for a in (d,e)]
            area=float(np.trapz(shear[0]-shear[1]))
            if n==160 and abs(area-interval['results'][shape]['contrasts']['D-E1']['difference'])>1e-10:
                raise ValueError('Saved point-shear integration drift')
            static[str(n)] = static_gap(d['z']*u_tau/nu,d['U']/u_tau,e['U']/u_tau,
                                         d['nut']/nu,e['nut']/nu,area)
            transfer_grid[str(n)]={}
            for name,anchored in (('flat',False),('wall_trace',True)):
                transfer_grid[str(n)][name]={str(k):transfer(geo,p,nu,k,anchored) for k in (640,1280)}
        result['static'][shape]=static
        result['harmonic'][shape]=transfer_grid
    contract=read(CONTRACT)
    channel=contract['channel']
    e=archived['profiles']['80']['E1']
    seed=seed_profile(channel)
    coeff=read(ROOT/channel['SA_coefficients_source'])['sa_coefficients']
    fixed=previous['triangle']['160']['b_star_plus']
    solved=fv_arm(channel,contract['caps_and_numerical_gates'],80,fixed,0.,e['pressure_offset_plus'],seed,coeff)
    if not solved['qualified']:
        raise ValueError('80-cell fixed-slip transfer did not meet inherited solver gates')
    result['static']['tri_75']={}
    for n in ('80','160'):
        data=archived['profiles'][n]
        d,e=data['D'],data['E1']
        y=(np.array(d['y_faces_plus'][1:])+d['y_faces_plus'][:-1])/2
        q=static_gap(y,np.array(d['U_plus']),np.array(e['U_plus']),np.array(d['nu_t_plus']),
                     np.array(e['nu_t_plus']),previous['triangle'][n]['integrated_shear_D_minus_E1star'])
        q['b_l2_plus']=e['l_u_plus']+q['best_mean_shift']
        result['static']['tri_75'][n]=q
    d=np.array(archived['profiles']['80']['D']['U_plus'])
    y=(np.array(solved['y_faces_plus'][1:])+solved['y_faces_plus'][:-1])/2
    gap=float(np.mean(np.interp(np.arange(100,151),y,d-np.array(solved['U_plus']))))
    expected=previous['triangle']['80']['b_star_plus']-fixed
    if abs(gap-expected)>1e-10:
        raise ValueError('Fixed-slip transfer failed the translation replay')
    result['fixed_160_slip_on_80']={'b_plus':fixed,'outer_gap':gap,'profile':solved}
    return result


if __name__=='__main__':
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    path=parser.parse_args().output
    result=run()
    result['producer_sha256']=sha256(Path(__file__))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
