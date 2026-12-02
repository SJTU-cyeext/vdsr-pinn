"""Residual matrices, implicit linear outputs and reduced-objective gradients."""
from __future__ import annotations
import numpy as np
from . import problem as physical
from .problem import Slope,MAIN
from .geometry import geometry_features,boundary_quadrature
from .features import displacement_basis,stress_blocks

def solve_linear_outputs(M, b):
    import jax.numpy as jnp
    scale = jnp.linalg.norm(M, axis=0)
    Z = M / scale
    Q, R = jnp.linalg.qr(Z, mode='reduced')
    ur, sing, vt = jnp.linalg.svd(R, full_matrices=False)
    c0 = vt.T @ ((ur.T @ (Q.T @ b)) / sing)
    r0 = b - Z @ c0
    dc = vt.T @ ((ur.T @ (Q.T @ r0)) / sing)
    c1 = c0 + dc
    coeff = c1 / scale
    res = M @ coeff - b
    kkt = jnp.linalg.norm(Z.T @ res) / (sing[0] * jnp.maximum(jnp.linalg.norm(res), 1e-30))
    return coeff, jnp.array([sing[-1] / sing[0], kkt])


def make_variational_ops(spec: dict, q_primary: dict, q_audit: dict, geom: Slope):
    """First-order variational operators with column scaling and refined QR output solve."""
    import jax
    import jax.numpy as jnp

    c_vol_s = float(np.sqrt(1.0 / (4.0 * (physical.LAM_PA + physical.MU_PA))))
    c_dev_s = float(np.sqrt(1.0 / (4.0 * physical.MU_PA)))
    c_shr_s = float(np.sqrt(1.0 / physical.MU_PA))
    c_vol_e = float(np.sqrt(physical.LAM_PA + physical.MU_PA))
    c_dev_e = float(np.sqrt(physical.MU_PA))
    c_shr_e = float(2.0 * np.sqrt(physical.MU_PA))
    c_skw = float(np.sqrt(physical.ALPHA_SK / (4.0 * physical.MU_PA)))
    Lz = geom.high_plateau_m
    inv_x, inv_z = 2.0 / geom.width_m, 2.0 / Lz

    def prep_q(qd: dict) -> dict:
        qg = geometry_features(qd['points_m'], qd['sides'], geom)
        scale_row = np.sqrt(qd['area_weights_m2'] / physical.EREF_JM)
        g_xx = qd['B_pa']
        g_zz = qd['sigma_g_zz_pa'] + qd['B_pa']
        b = np.concatenate((
            -scale_row * (c_vol_s * (g_xx + g_zz)),
            -scale_row * (c_dev_s * (g_xx - g_zz)),
            np.zeros_like(scale_row),
            np.zeros_like(scale_row),
        ))
        out = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in qg.items()}
        out['scale_row'] = jnp.asarray(scale_row, dtype=jnp.float64)
        out['b'] = jnp.asarray(b, dtype=jnp.float64)
        return out

    qp = prep_q(q_primary)
    qa = prep_q(q_audit)

    def trunk_jax(xi, w_sm, b_sm, w_k, b_k, rho, grho_x, grho_z):
        n = xi.shape[0]
        h_sm = jnp.tanh(xi @ w_sm + b_sm)
        dh_sm = 1.0 - h_sm * h_sm
        ones = jnp.ones((n, 1), dtype=jnp.float64)
        zeros = jnp.zeros((n, 1), dtype=jnp.float64)
        f_sm = jnp.concatenate((h_sm, ones), axis=1)
        gx_sm = jnp.concatenate((dh_sm * (w_sm[0:1, :] * inv_x), zeros), axis=1)
        gz_sm = jnp.concatenate((dh_sm * (w_sm[1:2, :] * inv_z), zeros), axis=1)

        h_k = jnp.tanh(xi @ w_k + b_k)
        dh_k = 1.0 - h_k * h_k
        rk = jnp.concatenate((h_k, ones), axis=1)
        rkx = jnp.concatenate((dh_k * (w_k[0:1, :] * inv_x), zeros), axis=1)
        rkz = jnp.concatenate((dh_k * (w_k[1:2, :] * inv_z), zeros), axis=1)

        f_k = rho[:, None] * rk
        gx_k = grho_x[:, None] * rk + rho[:, None] * rkx
        gz_k = grho_z[:, None] * rk + rho[:, None] * rkz
        return (jnp.concatenate((f_sm, f_k), axis=1),
                jnp.concatenate((gx_sm, gx_k), axis=1),
                jnp.concatenate((gz_sm, gz_k), axis=1))

    def build_M(hidden, q):
        sr = q['scale_row'][:, None]
        r0, r1, r2, r3 = [], [], [], []
        if spec['has_u']:
            pu, pxu, pzu = trunk_jax(q['xi'], hidden['u_w_sm'], hidden['u_b_sm'],
                                     hidden['u_w_k'], hidden['u_b_k'], q['rho'], q['grho_x'], q['grho_z'])
            ux_x = physical.US_M * (q['gmx_x'][:, None] * pu + q['mx'][:, None] * pxu)
            ux_z = physical.US_M * (q['mx'][:, None] * pzu)
            uz_x = physical.US_M * (q['zh'][:, None] * pxu)
            uz_z = physical.US_M * (pu / Lz + q['zh'][:, None] * pzu)
            r0.extend([-c_vol_e * ux_x, -c_vol_e * uz_z])
            r1.extend([-c_dev_e * ux_x, +c_dev_e * uz_z])
            r2.extend([-0.5 * c_shr_e * ux_z, -0.5 * c_shr_e * uz_x])
            r3.extend([jnp.zeros_like(ux_x), jnp.zeros_like(uz_z)])

        if spec['has_psi']:
            pp, pxp, pzp = trunk_jax(q['xi'], hidden['psi_w_sm'], hidden['psi_b_sm'],
                                     hidden['psi_w_k'], hidden['psi_b_k'], q['rho'], q['grho_x'], q['grho_z'])
            p10_x = (physical.PSI_S * q['gdhat_x'])[:, None]
            p10_z = (physical.PSI_S * q['gdhat_z'])[:, None]
            p1_x = physical.PSI_S * (q['gf_psi1_x'][:, None] * pp + q['f_psi1'][:, None] * pxp)
            p1_z = physical.PSI_S * (q['gf_psi1_z'][:, None] * pp + q['f_psi1'][:, None] * pzp)
            p2_x = physical.PSI_S * (q['gf_psi2_x'][:, None] * pp + q['f_psi2'][:, None] * pxp)
            p2_z = physical.PSI_S * (q['gf_psi2_z'][:, None] * pp + q['f_psi2'][:, None] * pzp)

            r0.extend([c_vol_s * p10_z, c_vol_s * p1_z, -c_vol_s * p2_x])
            r1.extend([c_dev_s * p10_z, c_dev_s * p1_z, +c_dev_s * p2_x])
            r2.extend([-0.5 * c_shr_s * p10_x, -0.5 * c_shr_s * p1_x, 0.5 * c_shr_s * p2_z])
            r3.extend([c_skw * p10_x, c_skw * p1_x, c_skw * p2_z])

        return jnp.vstack((
            sr * jnp.concatenate(r0, axis=1),
            sr * jnp.concatenate(r1, axis=1),
            sr * jnp.concatenate(r2, axis=1),
            sr * jnp.concatenate(r3, axis=1),
        ))

    def project(hidden):
        M = build_M(hidden, qp)
        coeff, check = solve_linear_outputs(M, qp['b'])
        res = M @ coeff - qp['b']
        return 0.5 * jnp.vdot(res, res), coeff, check

    def reduced_loss(hidden):
        M = build_M(hidden, qp)
        coeff, check = solve_linear_outputs(M, qp['b'])
        res = M @ jax.lax.stop_gradient(coeff) - qp['b']
        return 0.5 * jnp.vdot(res, res), (coeff, check)

    def eval_audit(hidden, coeff):
        M = build_M(hidden, qa)
        res = M @ coeff - qa['b']
        return 0.5 * jnp.vdot(res, res)

    return {
        'project': jax.jit(project),
        'reduced_vg': jax.jit(jax.value_and_grad(reduced_loss, has_aux=True)),
        'eval_audit': jax.jit(eval_audit),
    }


def prepare_mixed(qd,geom,order):
    assert geom.width_m==42 and geom.high_plateau_m==25
    bnd=boundary_quadrature(geom,order)
    q=geometry_features(qd['points_m'],qd['sides'],geom)
    q['sides']=qd['sides'];q['wb']=np.sqrt(qd['area_weights_m2']/physical.EREF_JM)
    q['we']=q['wb']*2/np.sqrt(physical.E_PA)
    def boundary(kind):
        pts=bnd[kind+'_points_m'];sides=np.ones(len(pts),int)
        z=geometry_features(pts,sides,geom)
        z.update(sides=sides,normal=bnd[kind+'_normals'],wt=np.sqrt(bnd[kind+'_weights_m']*2/physical.E_PA/physical.EREF_JM))
        return z
    top,itf=boundary('top'),boundary('int');n=len(qd['points_m'])
    rho=physical.hydraulic_loads(qd['head_m'],qd['sides'])['rho_kg_m3']
    factor=np.sqrt(1/(4*(physical.LAM_PA+physical.MU_PA)))
    rhs=np.concatenate((-2*factor*q['wb']*qd['B_pa'],np.zeros(3*n),q['we']*10*rho,
                        np.zeros(2*len(top['sides'])+2*len(itf['sides']))))
    return q,top,itf,rhs


def assemble_mixed(hidden,q,top,interface,xp=np):
    p,px,pz=displacement_basis(q,hidden,xp);nbu=p.shape[1]; n=len(p)
    ux=physical.US_M*(q['gmx_x'][:,None]*p+q['mx'][:,None]*px)
    uz=physical.US_M*q['mx'][:,None]*pz
    vx=physical.US_M*q['zh'][:,None]*px
    vz=physical.US_M*(p/25.+q['zh'][:,None]*pz)
    sc,scxz,sxx_x,szz_z,sxz_x,sxz_z=stress_blocks(q,hidden,q['sides'],xp)
    nbs=sc.shape[1];zs=xp.zeros((n,nbs));zu=xp.zeros((n,2*nbu))
    cvv=np.sqrt(1/(4*(physical.LAM_PA+physical.MU_PA)));cd=np.sqrt(1/(4*physical.MU_PA));cs=np.sqrt(1/physical.MU_PA)
    ev=np.sqrt(physical.LAM_PA+physical.MU_PA);ed=np.sqrt(physical.MU_PA)
    wb=q['wb'][:,None];we=q['we'][:,None]
    blocks=[wb*xp.concatenate((-ev*ux,-ev*vz,cvv*sc,cvv*sc,zs),axis=1),
            wb*xp.concatenate((-ed*ux,ed*vz,cd*sc,-cd*sc,zs),axis=1),
            wb*xp.concatenate((-np.sqrt(physical.MU_PA)*uz,-np.sqrt(physical.MU_PA)*vx,zs,zs,cs*scxz),axis=1),
            we*xp.concatenate((zu,sxx_x,zs,sxz_z),axis=1),
            we*xp.concatenate((zu,zs,szz_z,sxz_x),axis=1)]
    def tr_rows(data,sides):
        sc,sxz,*_=stress_blocks(data,hidden,sides,xp);nn=len(sc)
        zsu=xp.zeros((nn,2*nbu));zz=xp.zeros_like(sc)
        nx=data['normal'][:,0:1];nz=data['normal'][:,1:2]
        return xp.concatenate((zsu,nx*sc,zz,nz*sxz),axis=1),xp.concatenate((zsu,zz,nz*sc,nx*sxz),axis=1)
    tx,tz=tr_rows(top,top['sides']);blocks.extend((top['wt'][:,None]*tx,top['wt'][:,None]*tz))
    lo=tr_rows(interface,xp.zeros_like(interface['sides']));up=tr_rows(interface,xp.ones_like(interface['sides']))
    blocks.extend((interface['wt'][:,None]*(up[0]-lo[0]),interface['wt'][:,None]*(up[1]-lo[1])))
    return xp.concatenate(blocks,axis=0)


def make_ops(model,primary,audit,geom):
    import jax
    import jax.numpy as jnp
    if not jax.config.x64_enabled:raise ValueError('Mechanical operators require JAX FP64')
    if model!='stress_displacement':
        ops=make_variational_ops(physical.MODEL_SPECS[model],primary,audit,geom)
    else:
        def pack(d,order):
            return tuple({k:jnp.asarray(v) for k,v in x.items()} if isinstance(x,dict) else jnp.asarray(x)
                         for x in prepare_mixed(d,geom,order))
        q,t,i,b=pack(primary,48);qa,ta,ia,ba=pack(audit,72)
        def matrix(h):return assemble_mixed(h,q,t,i,jnp)
        def project(h):
            M=matrix(h);c,check=solve_linear_outputs(M,b);r=M@c-b
            return .5*jnp.vdot(r,r),c,check
        def reduced(h):
            M=matrix(h);c,check=solve_linear_outputs(M,b);r=M@jax.lax.stop_gradient(c)-b
            return .5*jnp.vdot(r,r),(c,check)
        def audited(h,c):
            r=assemble_mixed(h,qa,ta,ia,jnp)@c-ba
            return .5*jnp.vdot(r,r)
        ops={'project':jax.jit(project),'reduced_vg':jax.jit(jax.value_and_grad(reduced,has_aux=True)),
             'eval_audit':jax.jit(audited)}
    ops['audit_grad']=jax.jit(jax.grad(ops['eval_audit'],argnums=0))
    return ops
