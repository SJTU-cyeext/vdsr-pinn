"""Area-weighted stress, displacement and local-region comparisons."""
import numpy as np

def _finite_arrays(a,b,w):
    if w.ndim!=1 or len(w)==0 or not np.isfinite(w).all() or np.any(w<=0):raise ValueError('Nonempty finite positive area weights required')
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite predicted/reference fields cannot be scored')

def stress_error(prediction,reference,weights):
    a=np.asarray(prediction);b=np.asarray(reference);w=np.asarray(weights)
    _finite_arrays(a,b,w)
    if a.shape!=b.shape or a.shape!=(len(w),3):raise ValueError('Expected matched (N,3) stresses and N weights')
    factor=np.array([1.,1.,2.]);num=np.sum(w[:,None]*(a-b)**2*factor);den=np.sum(w[:,None]*b*b*factor)
    return float(np.sqrt(num/den)) if den>0 else None

def displacement_error(prediction,reference,weights):
    a=np.asarray(prediction);b=np.asarray(reference);w=np.asarray(weights)
    _finite_arrays(a,b,w)
    if a.shape!=b.shape or a.shape!=(len(w),2):raise ValueError('Expected matched (N,2) displacements and N weights')
    den=np.sum(w[:,None]*b*b)
    return float(np.sqrt(np.sum(w[:,None]*(a-b)**2)/den)) if den>0 else None

def low_lfs_region(prediction,reference,weights):
    prediction=np.asarray(prediction);reference=np.asarray(reference);w=np.asarray(weights)
    _finite_arrays(prediction,reference,w)
    a=prediction<1;b=reference<1
    if a.shape!=b.shape or a.shape!=w.shape:raise ValueError('Expected matching LFS and area arrays')
    if not np.isfinite(w).all() or np.any(w<=0):raise ValueError('Area weights must be finite and positive')
    union=float(w[a|b].sum());intersection=float(w[a&b].sum())
    return {'IoU':intersection/union if union else None,'both_empty':union==0,
       'predicted_area_m2':float(w[a].sum()),'reference_area_m2':float(w[b].sum()),
       'false_positive_m2':float(w[a&~b].sum()),'missed_m2':float(w[~a&b].sum())}

def mean_sd(values):
    values=np.asarray(values,dtype=float)
    if values.ndim!=1 or len(values)<2 or not np.isfinite(values).all():raise ValueError('At least two finite values required')
    return {'mean':float(values.mean()),'sample_sd':float(values.std(ddof=1)),'values':values.tolist()}

def paired_interval(first,second):
    first=np.asarray(first,dtype=float);second=np.asarray(second,dtype=float)
    if first.shape!=(5,) or second.shape!=(5,):raise ValueError('The published interval uses five paired initializations')
    result=mean_sd(first-second);half=2.7764451051977987*result['sample_sd']/np.sqrt(5)
    result['mean_95pct_t_interval']=[result['mean']-half,result['mean']+half]
    return result

def boundary_balance(stress,data,body_force):
    """Whole-boundary traction residuals and resultant balance; groups follow the data manifest."""
    stress=np.asarray(stress);normal=np.asarray(data['normals']);w=np.asarray(data['weights_m']);group=np.asarray(data['group_ids'])
    if stress.shape!=(len(w),3) or normal.shape!=(len(w),2):raise ValueError('Boundary data shapes do not agree')
    _finite_arrays(stress,normal,w)
    tr=np.column_stack((stress[:,0]*normal[:,0]+stress[:,2]*normal[:,1],stress[:,2]*normal[:,0]+stress[:,1]*normal[:,1]))
    lo=group==4;hi=group==5;top=group==0;ext=group<4
    if not (lo.any() and hi.any() and top.any()):raise ValueError('Missing boundary group')
    np.testing.assert_array_equal(data['points_m'][lo],data['points_m'][hi]);np.testing.assert_array_equal(w[lo],w[hi])
    rms=lambda a,ww:float(np.sqrt(np.sum(ww[:,None]*a*a)/ww.sum()))
    body=np.asarray(body_force);norm=np.linalg.norm(body)
    if not np.isfinite(body).all() or norm==0:raise ValueError('A finite nonzero body-force resultant is required')
    resultant=np.sum(w[ext,None]*tr[ext],axis=0)+body
    return {'ground_traction_rms_kPa':rms(tr[top],w[top])/1000.,
        'interface_jump_rms_kPa':rms(tr[hi]-tr[lo],w[lo])/1000.,
        'force_imbalance_percent':float(100*np.linalg.norm(resultant)/norm)}
