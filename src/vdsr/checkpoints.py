"""Strict numerical checkpoints; no pickle or partial loading."""
from pathlib import Path
import hashlib,json
import numpy as np
from .features import initialize
from .problem import COUNTS

def load_checkpoint(path,model):
    expected=initialize(model,3101)
    with np.load(path,allow_pickle=False) as f:state={k:f[k] for k in f.files}
    if set(state)!=set(expected)|{'coeff'}:raise ValueError('Checkpoint keys do not match the selected model')
    for k,v in expected.items():
        if state[k].shape!=v.shape or state[k].dtype!=np.float64:raise ValueError('Wrong shape or dtype: '+k)
    if state['coeff'].shape!=(COUNTS[model][1],) or state['coeff'].dtype!=np.float64:raise ValueError('Wrong linear output coefficients')
    if not all(np.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite checkpoint')
    return state

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,data):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,allow_nan=False)
def save_npz(path,data):
    with Path(path).open('xb') as f:np.savez(f,**data)
def tree_digest(data):
    h=hashlib.sha256()
    for k in sorted(data):h.update(k.encode());h.update(np.asarray(data[k],dtype='<f8').tobytes())
    return h.hexdigest()

def pack_state(hidden: dict, coeff: np.ndarray) -> dict:
    out = {k: np.asarray(v, dtype=np.float64) for k, v in hidden.items()}
    out['coeff'] = np.asarray(coeff, dtype=np.float64)
    return out

def unpack_state(state: dict) -> tuple[dict, np.ndarray]:
    hidden = {k: np.asarray(v, dtype=np.float64) for k, v in state.items() if k != 'coeff'}
    return hidden, np.asarray(state['coeff'], dtype=np.float64)
