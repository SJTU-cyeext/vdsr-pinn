"""Displacement, stress potentials, constitutive stress and directional reconstruction."""
from __future__ import annotations
import numpy as np
from . import problem as physical
from .problem import Slope,MAIN
from .geometry import geometry_features,reconstruction_frame
from .features import basis_numpy,displacement_basis,stress_blocks
from .checkpoints import unpack_state

def reconstruct_stress(strain, stream_stress, pressure, points_m, geom=MAIN):
    t,n = reconstruction_frame(points_m,geom)
    tx,tz=t.T; nx,nz=n.T
    et = strain[:,0]*tx**2+strain[:,1]*tz**2+2*strain[:,2]*tx*tz
    sn=stream_stress[:,0]*nx**2+stream_stress[:,1]*nz**2+2*stream_stress[:,2]*nx*nz
    q=stream_stress[:,0]*tx*nx+stream_stress[:,1]*tz*nz+stream_stress[:,2]*(tx*nz+tz*nx)
    st=physical.E_PA/(1-physical.NU**2)*et+physical.NU/(1-physical.NU)*sn-(1-2*physical.NU)/(1-physical.NU)*pressure
    return np.column_stack((sn*nx**2+st*tx**2+2*q*nx*tx,
                            sn*nz**2+st*tz**2+2*q*nz*tz,
                            sn*nx*nz+st*tx*tz+q*(nx*tz+nz*tx)))

def evaluate_variational(spec: dict, state: dict, points_m: np.ndarray, sides: np.ndarray,
                             B_pa: np.ndarray, sigma_g_zz_pa: np.ndarray, geom: Slope) -> dict:
    """Evaluate fields of any arm on arbitrary Slope."""
    qg = geometry_features(points_m, sides, geom)
    hidden, coeff = unpack_state(state)
    grho = np.column_stack((qg['grho_x'], qg['grho_z']))
    cursor = 0
    out = {}

    if spec['has_u']:
        ms, mk = spec['u_widths']
        nb = (ms + 1) + (mk + 1)
        a_ux = coeff[cursor:cursor + nb]; cursor += nb
        a_uz = coeff[cursor:cursor + nb]; cursor += nb
        phi_u, phix_u, phiz_u = basis_numpy(
            qg['xi'], hidden['u_w_sm'], hidden['u_b_sm'], hidden['u_w_k'], hidden['u_b_k'], qg['rho'], grho,
        )
        tux, tux_x, tux_z = phi_u @ a_ux, phix_u @ a_ux, phiz_u @ a_ux
        tuz, tuz_x, tuz_z = phi_u @ a_uz, phix_u @ a_uz, phiz_u @ a_uz
        mx, gmx_x, zh = qg['mx'], qg['gmx_x'], qg['zh']
        ux = physical.US_M * mx * tux
        uz = physical.US_M * zh * tuz
        eps_xx = physical.US_M * (gmx_x * tux + mx * tux_x)
        eps_zz = physical.US_M * (tuz / geom.high_plateau_m + zh * tuz_z)
        eps_xz = 0.5 * physical.US_M * (mx * tux_z + zh * tuz_x)
        tr_e = eps_xx + eps_zz
        sig_k = np.column_stack((
            physical.LAM_PA * tr_e + 2.0 * physical.MU_PA * eps_xx - B_pa,
            physical.LAM_PA * tr_e + 2.0 * physical.MU_PA * eps_zz - B_pa,
            2.0 * physical.MU_PA * eps_xz,
        ))
        out['u_m'] = np.column_stack((ux, uz))
        out['strain'] = np.column_stack((eps_xx, eps_zz, eps_xz))
        out['sigma_K_Pa'] = sig_k

    if spec['has_psi']:
        ms, mk = spec['psi_widths']
        nb = (ms + 1) + (mk + 1)
        c0 = float(coeff[cursor]); cursor += 1
        a_p1 = coeff[cursor:cursor + nb]; cursor += nb
        a_p2 = coeff[cursor:cursor + nb]; cursor += nb
        phi_p, phix_p, phiz_p = basis_numpy(
            qg['xi'], hidden['psi_w_sm'], hidden['psi_b_sm'], hidden['psi_w_k'], hidden['psi_b_k'], qg['rho'], grho,
        )
        tp1, tp1_x, tp1_z = phi_p @ a_p1, phix_p @ a_p1, phiz_p @ a_p1
        tp2, tp2_x, tp2_z = phi_p @ a_p2, phix_p @ a_p2, phiz_p @ a_p2
        f1, f1_x, f1_z = qg['f_psi1'], qg['gf_psi1_x'], qg['gf_psi1_z']
        f2, f2_x, f2_z = qg['f_psi2'], qg['gf_psi2_x'], qg['gf_psi2_z']
        psi1_x = physical.PSI_S * (c0 * qg['gdhat_x'] + f1_x * tp1 + f1 * tp1_x)
        psi1_z = physical.PSI_S * (c0 * qg['gdhat_z'] + f1_z * tp1 + f1 * tp1_z)
        psi2_x = physical.PSI_S * (f2_x * tp2 + f2 * tp2_x)
        psi2_z = physical.PSI_S * (f2_z * tp2 + f2 * tp2_z)
        sig_s = np.column_stack((psi1_z, sigma_g_zz_pa - psi2_x, 0.5 * (-psi1_x + psi2_z)))
        out['sigma_S_Pa'] = sig_s

    assert cursor == len(coeff)
    if spec['has_psi']:
        out['sigma_R_Pa']=reconstruct_stress(out['strain'],out['sigma_S_Pa'],B_pa,points_m,geom)
        out['sigma_M_Pa']=.5*(out['sigma_K_Pa']+out['sigma_S_Pa'])
        out['primary_stress_Pa']=out['sigma_R_Pa']
    else:
        out['primary_stress_Pa']=out['sigma_K_Pa']
    return out

def evaluate_mixed(state,points,sides,B,geom):
    q=geometry_features(points,sides,geom)
    p,px,pz=displacement_basis(q,state);nb=p.shape[1];c=state['coeff']
    a,b=c[:nb],c[nb:2*nb];ux=physical.US_M*q['mx']*(p@a);uz=physical.US_M*q['zh']*(p@b)
    eps=np.column_stack((physical.US_M*(q['gmx_x']*(p@a)+q['mx']*(px@a)),
                         physical.US_M*((p@b)/25+q['zh']*(pz@b)),
                         .5*physical.US_M*(q['mx']*(pz@a)+q['zh']*(px@b))))
    sc,sxz,*_=stress_blocks(q,state,sides);ns=sc.shape[1];off=2*nb
    sig=np.column_stack((sc@c[off:off+ns],sc@c[off+ns:off+2*ns],sxz@c[off+2*ns:off+3*ns]))
    tr=physical.LAM_PA*(eps[:,0]+eps[:,1]);sk=np.column_stack((tr+2*physical.MU_PA*eps[:,0]-B,tr+2*physical.MU_PA*eps[:,1]-B,2*physical.MU_PA*eps[:,2]))
    assert len(c)==off+3*ns
    return {'u_m':np.column_stack((ux,uz)),'strain':eps,'sigma_N_Pa':sig,'sigma_K_Pa':sk,'primary_stress_Pa':sig}

def evaluate(model,state,points_m,sides,B_pa,sigma_g_zz_pa,geom=MAIN):
    """Evaluate the fixed trained solution; inputs and results are in SI units."""
    if model=='stress_displacement':
        out=evaluate_mixed(state,points_m,sides,B_pa,geom)
    else:
        out=evaluate_variational(physical.MODEL_SPECS[model],state,points_m,sides,B_pa,sigma_g_zz_pa,geom)
    out['total_stress_Pa']=out['primary_stress_Pa']
    out['LFS']=physical.lfs(out['total_stress_Pa'],B_pa,sides)
    return out
