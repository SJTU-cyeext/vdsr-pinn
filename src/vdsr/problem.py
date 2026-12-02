"""Published layered-slope geometry, material laws and physical scales."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

W_M = 42.0
LZ_M = 25.0
RHO_S = 2636.0
RHO_W = 1000.0
GRAVITY = 10.0
E_PA = 10.0e6
NU = 0.35
MU_PA = E_PA / (2.0 * (1.0 + NU))
LAM_PA = E_PA * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
SS_PA = RHO_S * GRAVITY * LZ_M
US_M = SS_PA * LZ_M / E_PA
PSI_S = SS_PA * LZ_M
EREF_JM = SS_PA ** 2 * LZ_M ** 2 / E_PA
ALPHA_SK = 8.0
MODELS = ('displacement', 'stress_displacement', 'vdsr')
COUNTS = {'displacement': (144,100,244), 'stress_displacement': (111,136,247), 'vdsr': (144,105,249)}
MODEL_SPECS = {
    'displacement': {'has_u': True, 'has_psi': False, 'u_widths': (32,16), 'psi_widths': (0,0)},
    'vdsr': {'has_u': True, 'has_psi': True, 'u_widths': (16,8), 'psi_widths': (16,8)},
}
LBFGS_OPTIONS = {'maxiter':200,'maxfun':5000,'maxcor':20,'maxls':20,'ftol':1e-15,'gtol':1e-10}

@dataclass(frozen=True)
class Slope:
    name: str
    width_m: float = 42.0
    high_plateau_m: float = 25.0
    low_plateau_m: float = 19.0
    crest_x_m: float = 18.0
    toe_x_m: float = 32.0
    upper_thickness_m: float = 2.0
    inv_left_m: float = 14.0
    inv_right_m: float = 35.0
    inv_bottom_m: float = 17.0

    @property
    def slope_tan(self) -> float:
        return (self.high_plateau_m - self.low_plateau_m) / (self.toe_x_m - self.crest_x_m)

    @property
    def slope_angle_deg(self) -> float:
        return math.degrees(math.atan(self.slope_tan))

    @property
    def area_m2(self) -> float:
        a_left = self.crest_x_m * self.high_plateau_m
        a_mid = 0.5 * (self.high_plateau_m + self.low_plateau_m) * (self.toe_x_m - self.crest_x_m)
        a_right = (self.width_m - self.toe_x_m) * self.low_plateau_m
        return a_left + a_mid + a_right

    def top_z(self, x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64)
        sl = self.high_plateau_m - self.slope_tan * (xv - self.crest_x_m)
        return np.where(xv <= self.crest_x_m, self.high_plateau_m, np.where(xv >= self.toe_x_m, self.low_plateau_m, sl))

    def interface_z(self, x: np.ndarray) -> np.ndarray:
        return self.top_z(x) - self.upper_thickness_m

MAIN=Slope(name='layered_slope')

def hydraulic_loads(head_m, sides):
    """Brooks--Corey saturation, bulk density and pore-pressure stress (SI units)."""
    h = np.asarray(head_m, dtype=np.float64)
    upper = np.asarray(sides) == 1
    # Preserve the original cm^-1 to m^-1 conversion, including its FP64 rounding.
    alpha = np.where(upper, 0.068 * 100.0, 0.027 * 100.0)
    exponent = np.where(upper, .322, .131)
    theta_s = np.where(upper, .412, .385)
    theta_r = np.where(upper, .041, .090)
    se = np.maximum(-alpha*h, 1.)**(-exponent)
    theta = theta_r + (theta_s-theta_r)*se
    return {'B_pa': RHO_W*GRAVITY*se*h,
            'rho_kg_m3': RHO_S*(1-theta_s)+RHO_W*theta,
            'theta':theta, 'saturation':se}

def lfs(total_stress_pa, B_pa, sides):
    """In-plane Mohr--Coulomb local factor of safety, tension-positive stress."""
    sig=np.asarray(total_stress_pa,dtype=np.float64)
    cohesion=np.where(np.asarray(sides)==1,3000.,6000.)
    phi=np.deg2rad(35.)
    mean_effective=-.5*(sig[:,0]+sig[:,1])-np.asarray(B_pa)
    radius=np.sqrt((.5*(sig[:,0]-sig[:,1]))**2+sig[:,2]**2+1e-12)
    return (cohesion*np.cos(phi)+mean_effective*np.sin(phi))/radius
