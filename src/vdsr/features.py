"""Feature banks, fixed initialization and direct-stress output factors."""
import numpy as np
from . import problem as physical
from .problem import COUNTS

def basis_numpy(xi, w_sm, b_sm, w_k, b_k, rho, grho):
    """Evaluate feature bank phi(x,z) and its spatial derivatives for one field pair."""
    n = len(xi)
    inv_scale = np.array([1.0 / 21.0, 1.0 / 12.5], dtype=np.float64)
    z_sm = xi @ w_sm + b_sm
    h_sm = np.tanh(z_sm)
    dh_sm = 1.0 - h_sm * h_sm
    f_sm = np.concatenate((h_sm, np.ones((n, 1))), axis=1)
    gx_sm = np.concatenate((dh_sm * (w_sm[0, :][None, :] * inv_scale[0]), np.zeros((n, 1))), axis=1)
    gz_sm = np.concatenate((dh_sm * (w_sm[1, :][None, :] * inv_scale[1]), np.zeros((n, 1))), axis=1)

    z_k = xi @ w_k + b_k
    h_k = np.tanh(z_k)
    dh_k = 1.0 - h_k * h_k
    raw_k = np.concatenate((h_k, np.ones((n, 1))), axis=1)
    raw_kx = np.concatenate((dh_k * (w_k[0, :][None, :] * inv_scale[0]), np.zeros((n, 1))), axis=1)
    raw_kz = np.concatenate((dh_k * (w_k[1, :][None, :] * inv_scale[1]), np.zeros((n, 1))), axis=1)

    f_k = rho[:, None] * raw_k
    gx_k = grho[:, 0:1] * raw_k + rho[:, None] * raw_kx
    gz_k = grho[:, 1:2] * raw_k + rho[:, None] * raw_kz

    phi = np.concatenate((f_sm, f_k), axis=1)
    phi_x = np.concatenate((gx_sm, gx_k), axis=1)
    phi_z = np.concatenate((gz_sm, gz_k), axis=1)
    return phi, phi_x, phi_z


def initialize(model,seed):
    """Initialize the published nested feature banks in their original random order."""
    ru=np.random.default_rng(np.random.SeedSequence([seed,11]))
    rp=np.random.default_rng(np.random.SeedSequence([seed,22]))
    def trunk(rng,ms,mk):
        return {'w_sm':rng.normal(0,1.2,(2,ms)),'b_sm':rng.uniform(-1,1,ms),
                'w_k':rng.normal(0,1.2,(2,mk)),'b_k':rng.uniform(-1,1,mk)}
    u=trunk(ru,32,16);psi=trunk(rp,16,8)
    ms,mk=(32,16) if model=='displacement' else (16,8)
    out={f'u_{k}':v[...,:(ms if k.endswith('sm') else mk)].copy() for k,v in u.items()}
    if model=='vdsr':out.update({f'psi_{k}':v.copy() for k,v in psi.items()})
    elif model=='stress_displacement':
        out.update(s_w_sm=psi['w_sm'][:,:13].copy(),s_b_sm=psi['b_sm'][:13].copy(),
                   s_w_k=np.empty((2,0)),s_b_k=np.empty(0))
    assert sum(v.size for v in out.values())==COUNTS[model][0]
    return out


def direct_stress_basis(qg,hidden,xp=np):
    """Shared hidden stress features and independent material output coefficients."""
    xi=qg['xi']; h1=xp.tanh(xi@hidden['s_w_sm']+hidden['s_b_sm'])
    h2=xp.tanh(xi@hidden['s_w_k']+hidden['s_b_k'])
    one=xp.ones((xi.shape[0],1));zero=xp.zeros_like(one)
    val=xp.concatenate((h1,h2,one),axis=1)
    dx=xp.concatenate(((1-h1*h1)*hidden['s_w_sm'][0:1]/21.,(1-h2*h2)*hidden['s_w_k'][0:1]/21.,zero),axis=1)
    dz=xp.concatenate(((1-h1*h1)*hidden['s_w_sm'][1:2]/12.5,(1-h2*h2)*hidden['s_w_k'][1:2]/12.5,zero),axis=1)
    return val,dx,dz


def displacement_basis(qg,hidden,xp=np):
    xi=qg['xi'];h1=xp.tanh(xi@hidden['u_w_sm']+hidden['u_b_sm'])
    h2=xp.tanh(xi@hidden['u_w_k']+hidden['u_b_k'])
    one=xp.ones((xi.shape[0],1));zero=xp.zeros_like(one)
    sm=xp.concatenate((h1,one),axis=1); kk=xp.concatenate((h2,one),axis=1)
    sx=xp.concatenate(((1-h1*h1)*hidden['u_w_sm'][0:1]/21.,zero),axis=1)
    sz=xp.concatenate(((1-h1*h1)*hidden['u_w_sm'][1:2]/12.5,zero),axis=1)
    kx=xp.concatenate(((1-h2*h2)*hidden['u_w_k'][0:1]/21.,zero),axis=1)
    kz=xp.concatenate(((1-h2*h2)*hidden['u_w_k'][1:2]/12.5,zero),axis=1)
    p=xp.concatenate((sm,qg['rho'][:,None]*kk),axis=1)
    px=xp.concatenate((sx,qg['grho_x'][:,None]*kk+qg['rho'][:,None]*kx),axis=1)
    pz=xp.concatenate((sz,qg['grho_z'][:,None]*kk+qg['rho'][:,None]*kz),axis=1)
    return p,px,pz


def stress_blocks(qg,hidden,sides,xp=np):
    p,px,pz=direct_stress_basis(qg,hidden,xp)
    masks=[(sides==side).astype(p.dtype)[:,None] for side in (0,1)]
    p=xp.concatenate([p*m for m in masks],axis=1)
    px=xp.concatenate([px*m for m in masks],axis=1)
    pz=xp.concatenate([pz*m for m in masks],axis=1)
    rz=qg['mx']*qg['zh']; rx=qg['gmx_x']*qg['zh'];rz_z=qg['mx']/25.
    return physical.SS_PA*p,physical.SS_PA*rz[:,None]*p,physical.SS_PA*px,physical.SS_PA*pz,physical.SS_PA*(rx[:,None]*p+rz[:,None]*px),physical.SS_PA*(rz_z[:,None]*p+rz[:,None]*pz)
