"""Portable evaluation of the two frozen hydraulic MLPs.

This module implements affine layers, tanh and the documented initial-head
mapping directly. It neither imports nor distributes the original training
framework. Spatial derivatives remain available through ``jax_point_function``.
"""
from pathlib import Path
import hashlib,json
import numpy as np

class HydraulicModel:
    def __init__(self,directory):
        directory=Path(directory)
        self.manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
        self.parameters={}
        for stage in ('antecedent','storm'):
            meta=self.manifest['stages'][stage];path=directory/(stage+'.npz')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['npz_sha256']:
                raise ValueError('Hydraulic checkpoint checksum mismatch: '+stage)
            arch=meta['architecture']
            if arch['num_layers']!=6 or arch['hidden_dim']!=256 or arch['hydraulic_outputs']!=3 or arch['activation']!='tanh':
                raise ValueError('Unsupported hydraulic architecture')
            if any(arch.get(k) is not None for k in ('fourier_emb','periodicity','reparam')):
                raise ValueError('This portable reader supports the published plain MLP only')
            with np.load(path,allow_pickle=False) as data:params={k:data[k] for k in data.files}
            expected={f'params__{branch}_hydraulic__Dense_{i}__{kind}' for branch in ('upper','lower') for i in range(7) for kind in ('kernel','bias')}
            if set(params)!=expected:raise ValueError('Unexpected hydraulic parameter keys')
            for branch in ('upper','lower'):
                for i in range(7):
                    size=3 if i==6 else 256;nin=3 if i==0 else 256
                    key=f'params__{branch}_hydraulic__Dense_{i}__'
                    if params[key+'kernel'].shape!=(nin,size) or params[key+'bias'].shape!=(size,):raise ValueError('Invalid MLP shape')
            if not all(np.isfinite(v).all() for v in params.values()):raise ValueError('Nonfinite hydraulic parameters')
            self.parameters[stage]=params

    def _branch_raw(self,stage,tau,x_m,z_m,side,xp,params):
        scale=self.manifest['stages'][stage]['scales'];arch=self.manifest['stages'][stage]['architecture']
        x=x_m/scale['x_m'];z=z_m/scale['z_m']
        if side==1 and arch.get('upper_z_scale') is not None:
            z=(z-arch['upper_z_center'])/arch['upper_z_scale']
        v=xp.stack((tau,x,z),axis=-1)
        branch='upper' if side==1 else 'lower'
        for i in range(7):
            prefix=f'params__{branch}_hydraulic__Dense_{i}__'
            v=xp.dot(v,params[stage][prefix+'kernel'])+params[stage][prefix+'bias']
            if i<6:v=xp.tanh(v)
        return v

    def _branch_fields(self,stage,tau,x_m,z_m,side,xp,params):
        scale=self.manifest['stages'][stage]['scales']
        raw=self._branch_raw(stage,tau,x_m,z_m,side,xp,params)
        if stage=='antecedent':initial=8.0-z_m
        else:initial=self._branch_fields('antecedent',xp.ones_like(tau),x_m,z_m,side,xp,params)[...,0]
        head=initial+xp.maximum(tau,0.0)*scale['head_m']*raw[...,0]
        return xp.stack((head,scale['flux_m_per_s']*raw[...,1],scale['flux_m_per_s']*raw[...,2]),axis=-1)

    def predict(self,points_m,sides,tau=1.0,stage='storm',chunk_size=4096):
        if stage not in self.parameters:raise ValueError('Unknown hydraulic stage')
        points=np.asarray(points_m,dtype=np.float64);sides=np.asarray(sides)
        if points.ndim!=2 or points.shape[1]!=2 or sides.shape!=(len(points),):raise ValueError('Expected (N,2) points and N material sides')
        if not np.isin(sides,[0,1]).all() or not 0<=tau<=1:raise ValueError('Invalid material side or normalized time')
        if chunk_size<=0:raise ValueError('chunk_size must be positive')
        params={stage:{k:v.astype(np.float64) for k,v in pp.items()} for stage,pp in self.parameters.items()}
        out=np.empty((len(points),3))
        for side in (0,1):
            ids=np.flatnonzero(sides==side)
            for offset in range(0,len(ids),chunk_size):
                ix=ids[offset:offset+chunk_size];xy=points[ix]
                out[ix]=self._branch_fields(stage,np.full(len(ix),tau,dtype=np.float64),xy[:,0],xy[:,1],side,np,params)
        return {'head_m':out[:,0],'flux_m_per_s':out[:,1:]}

    def jax_point_function(self,side,stage='storm'):
        """Return f([tau,x_m,z_m]) -> [head,qx,qz] with coordinate derivatives intact."""
        import jax
        import jax.numpy as jnp
        if not jax.config.x64_enabled:raise ValueError('Enable JAX FP64 before constructing mechanical hydraulic inputs')
        if side not in (0,1) or stage not in self.parameters:raise ValueError('Unknown material side or stage')
        params={name:{k:jax.lax.stop_gradient(jnp.asarray(v,dtype=jnp.float64)) for k,v in pp.items()} for name,pp in self.parameters.items()}
        def field(t_x_z):
            return self._branch_fields(stage,t_x_z[0],t_x_z[1],t_x_z[2],side,jnp,params)
        return jax.jit(field)
