"""Explicit run configuration and input validation for the published comparisons."""
from dataclasses import dataclass,fields
from pathlib import Path
import hashlib,json
import numpy as np
from .problem import MAIN,MODELS,hydraulic_loads

@dataclass(frozen=True)
class RunConfig:
    model: str
    case: str
    primary: str
    audit: str
    seed: int=3101
    adam_updates: int=2000
    lbfgs_iterations: int=200
    wall_seconds: float=21600.
    hydraulic_source: str='pinn_head'
    comparison_role: str='principal'

    @classmethod
    def read(cls,path):
        raw=json.loads(Path(path).read_text(encoding='utf-8'))
        extra=set(raw)-{f.name for f in fields(cls)}
        if extra:raise ValueError('Unsupported configuration keys: '+', '.join(sorted(extra)))
        result=cls(**raw)
        if result.model not in MODELS:raise ValueError('Unknown mechanical method')
        if any(type(v) is not int for v in (result.seed,result.adam_updates,result.lbfgs_iterations)):raise ValueError('Seed and iteration counts must be integers')
        if result.seed<0:raise ValueError('seed must be nonnegative')
        if result.adam_updates<1 or not 0<=result.lbfgs_iterations<=200 or not np.isfinite(result.wall_seconds) or result.wall_seconds<=0:raise ValueError('Invalid optimizer budget')
        if result.hydraulic_source not in ('pinn_head','fem_head'):raise ValueError('Unknown hydraulic source')
        if result.comparison_role not in ('principal','hydraulic_input_diagnostic'):raise ValueError('Unknown comparison role')
        if result.comparison_role=='principal' and result.hydraulic_source!='pinn_head':raise ValueError('The principal comparison uses PINN hydraulic loading')
        if any(not isinstance(v,str) or not v for v in (result.case,result.primary,result.audit)):raise ValueError('Case and input paths must be nonempty strings')
        return result

def validate_run_inputs(config,directory):
    directory=Path(directory).resolve();manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    for level,name in [('primary',config.primary),('audit',config.audit)]:
        path=(directory/name).resolve()
        if not path.is_relative_to(directory):raise ValueError('Training input escapes the data root')
        entry=manifest['files'].get(name)
        if entry is None or entry['role']!='mechanical_training_quadrature':raise ValueError('Only registered physical quadrature is accepted for training')
        if (entry['hydraulic_source'],entry['comparison_role'],entry['case'],entry['quadrature_level'])!=(config.hydraulic_source,config.comparison_role,config.case,level):
            raise ValueError('Training configuration and data provenance disagree')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Training data checksum mismatch')

def load_quadrature(path):
    required=('points_m','sides','area_weights_m2','head_m','B_pa','sigma_g_zz_pa')
    with np.load(path,allow_pickle=False) as data:
        missing=set(required)-set(data.files)
        if missing:raise ValueError('Missing physical input arrays: '+str(sorted(missing)))
        q={k:np.asarray(data[k]) for k in required}
    n=len(q['points_m'])
    if not n or q['points_m'].shape!=(n,2):raise ValueError('Expected a nonempty (N,2) point array')
    if any(q[k].shape!=(n,) for k in required[1:]):raise ValueError('Incompatible quadrature array lengths')
    if not all(np.isfinite(v).all() for v in q.values()):raise ValueError('Nonfinite physical input')
    if not np.isin(q['sides'],[0,1]).all():raise ValueError('Material sides must be 0 (lower) or 1 (upper)')
    if np.any(q['area_weights_m2']<=0):raise ValueError('Area weights must be positive')
    if not np.isclose(q['area_weights_m2'].sum(),MAIN.area_m2,rtol=0,atol=1e-8):raise ValueError('Quadrature does not cover the published 948 m2 slope')
    xy=q['points_m'];height=MAIN.top_z(xy[:,0])
    if np.any((xy[:,0]<0)|(xy[:,0]>MAIN.width_m)|(xy[:,1]<0)|(xy[:,1]>height+1e-10)):raise ValueError('Quadrature point outside the slope')
    B=hydraulic_loads(q['head_m'],q['sides'])['B_pa']
    if not np.allclose(B,q['B_pa'],rtol=2e-12,atol=1e-7):raise ValueError('Pressure load is inconsistent with the supplied head and material side')
    if np.any(q['sigma_g_zz_pa']>1e-7):raise ValueError('Self-weight stress has the wrong sign')
    q['sides']=q['sides'].astype(np.int64)
    for k in set(q)-{'sides'}:q[k]=q[k].astype(np.float64)
    return q

def verify_data(directory):
    directory=Path(directory).resolve();manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    for name,entry in manifest['files'].items():
        path=(directory/name).resolve()
        if not path.is_relative_to(directory):raise ValueError('Data manifest path escapes its root')
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Missing or changed data: '+name)
    return {'verified_files':len(manifest['files']),'data_version':manifest['data_version']}
