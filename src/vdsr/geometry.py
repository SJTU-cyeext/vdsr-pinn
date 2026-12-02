"""Geometry operations used by the published method."""
from __future__ import annotations
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from .problem import Slope,MAIN

def ground_distance(x: np.ndarray, z: np.ndarray, geom: Slope):
    """R-function boundary value and first derivatives, evaluated without subtractive cancellation."""
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    m_tan = geom.slope_tan
    a = geom.high_plateau_m - z
    b = geom.low_plateau_m - z
    d = geom.high_plateau_m - m_tan * (x - geom.crest_x_m) - z
    ga = np.column_stack((np.zeros_like(x), np.full_like(z, -1.0)))
    gb = np.column_stack((np.zeros_like(x), np.full_like(z, -1.0)))
    gd = np.column_stack((np.full_like(x, -m_tan), np.full_like(z, -1.0)))

    r2_bd = b * b + d * d
    pos_bd = r2_bd > 0.0
    r_bd_safe = np.sqrt(np.where(pos_bd, r2_bd, 1.0))
    r_bd = np.where(pos_bd, r_bd_safe, 0.0)
    sum_bd = b + d
    v = np.where(
        sum_bd >= 0.0,
        sum_bd + r_bd,
        np.where(pos_bd, (-2.0 * b * d) / (r_bd_safe - sum_bd), 0.0),
    )
    wb = np.where(pos_bd, np.where(b >= 0.0, 1.0 + b / r_bd_safe, (d * d) / (r_bd_safe * (r_bd_safe - b))), 0.0)
    wd = np.where(pos_bd, np.where(d >= 0.0, 1.0 + d / r_bd_safe, (b * b) / (r_bd_safe * (r_bd_safe - d))), 0.0)
    gv = wb[:, None] * gb + wd[:, None] * gd

    r2_av = a * a + v * v
    pos_av = r2_av > 0.0
    r_av_safe = np.sqrt(np.where(pos_av, r2_av, 1.0))
    r_av = np.where(pos_av, r_av_safe, 0.0)
    sum_av = a + v
    D = np.where(
        sum_av > 0.0,
        (2.0 * a * v) / (sum_av + r_av_safe),
        sum_av - r_av,
    )
    wa = np.where(pos_av, np.where(a >= 0.0, (v * v) / (r_av_safe * (r_av_safe + a)), 1.0 - a / r_av_safe), 0.0)
    wv = np.where(pos_av, np.where(v >= 0.0, (a * a) / (r_av_safe * (r_av_safe + v)), 1.0 - v / r_av_safe), 0.0)
    gD = wa[:, None] * ga + wv[:, None] * gv
    return D, gD


def boundary_factors(points_m: np.ndarray, sides: np.ndarray, geom: Slope):
    """Boundary and interface factors with exact first coordinate derivatives."""
    pts = np.asarray(points_m, dtype=np.float64)
    sds = np.asarray(sides, dtype=np.int64)
    x, z = pts[:, 0], pts[:, 1]
    z0 = np.zeros_like(z)
    Lz = geom.high_plateau_m

    D, gD = ground_distance(x, z, geom)
    D0, gD0 = ground_distance(x, z0, geom)
    dhat = D / D0
    gdhat = np.column_stack(((gD[:, 0] * D0 - D * gD0[:, 0]) / (D0 * D0), gD[:, 1] / D0))
    DI, gDI = ground_distance(x, z + geom.upper_thickness_m, geom)
    mask0 = (sds == 0).astype(np.float64)
    rho = mask0 * (DI / Lz)
    grho = mask0[:, None] * (gDI / Lz)
    return {'dhat': dhat, 'gdhat': gdhat, 'rho': rho, 'grho': grho}



def geometry_features(points_m: np.ndarray, sides: np.ndarray, geom: Slope) -> dict:
    """Prepare the fixed geometric factors for network values and first derivatives."""
    pts = np.asarray(points_m, dtype=np.float64)
    sds = np.asarray(sides, dtype=np.int64)
    gf = boundary_factors(pts, sds, geom)
    x, z = pts[:, 0], pts[:, 1]
    W, Lz = geom.width_m, geom.high_plateau_m
    xh = x / W
    zh = z / Lz
    mx = xh * (1.0 - xh)
    gmx_x = (1.0 - 2.0 * xh) / W
    dhat, gdhat = gf['dhat'], gf['gdhat']
    f_psi1 = zh * dhat
    gf_psi1_x = zh * gdhat[:, 0]
    gf_psi1_z = dhat / Lz + zh * gdhat[:, 1]
    f_psi2 = mx * dhat
    gf_psi2_x = gmx_x * dhat + mx * gdhat[:, 0]
    gf_psi2_z = mx * gdhat[:, 1]
    xi = pts / np.array([0.5 * W, 0.5 * Lz]) - 1.0
    return {
        'xi': xi,
        'mx': mx, 'gmx_x': gmx_x,
        'zh': zh,
        'dhat': dhat, 'gdhat_x': gdhat[:, 0], 'gdhat_z': gdhat[:, 1],
        'f_psi1': f_psi1, 'gf_psi1_x': gf_psi1_x, 'gf_psi1_z': gf_psi1_z,
        'f_psi2': f_psi2, 'gf_psi2_x': gf_psi2_x, 'gf_psi2_z': gf_psi2_z,
        'rho': gf['rho'], 'grho_x': gf['grho'][:, 0], 'grho_z': gf['grho'][:, 1],
    }


def reconstruction_frame(points_m, geom=MAIN):
    """Align both open ground and interface facets, using no fitted width."""
    p = np.asarray(points_m, dtype=float)
    dg, gg = ground_distance(p[:, 0], p[:, 1], geom)
    di, gi = ground_distance(p[:, 0], p[:, 1]+geom.upper_thickness_m, geom)
    g = -di[:, None]**2*gg-dg[:, None]**2*gi
    norm = np.linalg.norm(g, axis=1)
    if np.any(norm < 1e-20):
        raise ValueError('Degenerate frame; open facets exclude undefined vertices')
    n = g/norm[:, None]
    return np.column_stack((n[:, 1], -n[:, 0])), n


def boundary_quadrature(geom: Slope = MAIN, order: int = 48) -> dict:
    """Exact 1D Gauss-Legendre quadrature along Gamma_top and paired sides of Gamma_I."""
    q, w = leggauss(order)
    u, wu = 0.5 * (q + 1.0), 0.5 * w
    segs = [
        (0.0, geom.crest_x_m, 0.0, 1.0, 1.0),
        (geom.crest_x_m, geom.toe_x_m, geom.slope_tan / math.hypot(1.0, geom.slope_tan),
         1.0 / math.hypot(1.0, geom.slope_tan), math.hypot(1.0, geom.slope_tan)),
        (geom.toe_x_m, geom.width_m, 0.0, 1.0, 1.0),
    ]
    top_pts, top_nrm, top_w = [], [], []
    int_pts, int_nrm, int_w = [], [], []
    for xa, xb, nx, nz, ds_dx in segs:
        xp = xa + (xb - xa) * u
        wt = (xb - xa) * ds_dx * wu
        top_pts.append(np.column_stack((xp, geom.top_z(xp))))
        top_nrm.append(np.column_stack((np.full_like(xp, nx), np.full_like(xp, nz))))
        top_w.append(wt)
        int_pts.append(np.column_stack((xp, geom.interface_z(xp))))
        int_nrm.append(np.column_stack((np.full_like(xp, nx), np.full_like(xp, nz))))
        int_w.append(wt)
    return {
        'top_points_m': np.concatenate(top_pts),
        'top_normals': np.concatenate(top_nrm),
        'top_weights_m': np.concatenate(top_w),
        'int_points_m': np.concatenate(int_pts),
        'int_normals': np.concatenate(int_nrm),
        'int_weights_m': np.concatenate(int_w),
    }
