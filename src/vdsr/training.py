"""Fixed Adam--L-BFGS training; importing this module does not train."""
import hashlib,json,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from .problem import COUNTS,LBFGS_OPTIONS
from .features import initialize
from .checkpoints import save_npz,write_json,pack_state,sha,tree_digest

def now():return datetime.now(timezone.utc).isoformat()
def event(name,**kwargs):print(json.dumps({"event":name,**kwargs}),flush=True)

def calibrate_armijo_rate(ops: dict, init_hidden_jax: dict) -> float:
    """Physics-objective Armijo calibration (start=0.01, factor=0.5)."""
    import jax
    import jax.numpy as jnp
    import optax

    (base_val, (_, chk0)), grad_h = ops['reduced_vg'](init_hidden_jax)
    assert float(chk0[0]) > 1e-11 and float(chk0[1]) <= 1e-8
    unit_tx = optax.adam(1.0, b1=0.9, b2=0.999, eps=1e-8)
    d_adam, _ = unit_tx.update(grad_h, unit_tx.init(init_hidden_jax), init_hidden_jax)
    descent = float(sum(jnp.vdot(grad_h[k], d_adam[k]) for k in sorted(init_hidden_jax)))
    assert descent < 0.0
    for k_probe in range(32):
        rate = 0.01 * (0.5 ** k_probe)
        trial_h = optax.apply_updates(init_hidden_jax, jax.tree_util.tree_map(lambda u: rate * u, d_adam))
        c_val, _, c_cond = ops['project'](trial_h)
        cv_f = float(c_val)
        if np.isfinite(cv_f) and float(c_cond[0]) > 1e-11 and float(c_cond[1]) <= 1e-8:
            if cv_f <= float(base_val) + 1e-4 * rate * descent:
                return rate
    raise RuntimeError('No admissible Armijo step found')

def check_inner(value,check):
    if not np.isfinite(float(value)) or not np.isfinite(np.asarray(check)).all():raise FloatingPointError('Nonfinite projection')
    if float(check[0])<=1e-11 or float(check[1])>1e-8:
        raise FloatingPointError(f'Inner check failed: rank={float(check[0])}, KKT={float(check[1])}')


def audit(ops,h,enforce_gradient=False):
    import jax
    (value,(coeff,check)),gp=ops['reduced_vg'](h)
    fa=ops['eval_audit'](h,coeff);ga=ops['audit_grad'](h,coeff)
    jax.block_until_ready(fa);check_inner(value,check)
    nc=np.sqrt(sum(float(np.vdot(v,v)) for v in gp.values()))
    nf=np.sqrt(sum(float(np.vdot(v,v)) for v in ga.values()))
    nd=np.sqrt(sum(float(np.vdot(gp[k]-ga[k],gp[k]-ga[k])) for k in gp))
    rel=nd/max(nf,1e-14)
    objective_rel=abs(float(value-fa))/max(abs(float(fa)),1e-12)
    row={'objective_primary':float(value),'objective_audit':float(fa),'objective_relative_difference':objective_rel,
         'coarse_gradient_norm':nc,'fine_gradient_norm':nf,'absolute_gradient_difference':nd,
         'original_relative_gradient_difference':rel,'original_gradient_1pct_pass':bool(rel<=.01),
         'role':'nonstationary_preflight_gate' if enforce_gradient else 'terminal_stationarity_sensitive_diagnostic',
         'rank_ratio':float(check[0]),'kkt_relative':float(check[1])}
    assert objective_rel<=.01, row
    if enforce_gradient:assert rel<=.01,row
    return row,np.asarray(coeff)


def train_one(run,case,model,seed,ops,adam_updates,lbfgs_iterations,deadline,preflight=False,hydraulic_source='pinn_head',comparison_role='principal'):
    import jax,jax.numpy as jnp,optax
    from jax.flatten_util import ravel_pytree
    from scipy.optimize import minimize
    if not jax.config.x64_enabled:raise ValueError('Mechanical training requires JAX FP64')
    run.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();h={k:jnp.asarray(v) for k,v in initialize(model,seed).items()}
    save_npz(run/'initial_hidden.npz',{k:np.asarray(v) for k,v in h.items()})
    write_json(run/'run_manifest.json',{'case':case,'model':model,'seed':seed,'started_utc':now(),
                 'adam_budget':adam_updates,'lbfgs_iteration_limit':lbfgs_iterations,'counts':COUNTS[model],
                 'preflight':preflight,'hydraulic_source':hydraulic_source,'FEM_hydraulic_input':hydraulic_source=='fem_head',
                 'FEM_mechanical_labels_used':False,'comparison_role':comparison_role,'FEM_informed_quadrature':comparison_role=='hydraulic_input_diagnostic',
                 'initial_digest':tree_digest(initialize(model,seed))})
    def time_guard():
        if time.perf_counter()>deadline:raise TimeoutError('Frozen resource ceiling reached')
    lr=calibrate_armijo_rate(ops,h)
    tx=optax.adam(lr,b1=.9,b2=.999,eps=1e-8);opt=tx.init(h)
    @jax.jit
    def step(hh,oo):
        (value,(coef,checks)),gradient=ops['reduced_vg'](hh)
        update,newopt=tx.update(gradient,oo,hh)
        return optax.apply_updates(hh,update),newopt,value,checks
    warm_h,warm_o,_,_=step(h,opt);warm_h,warm_o,warm_v,_=step(warm_h,warm_o)
    jax.block_until_ready(warm_v) # Discarded warmup; original h and opt remain unchanged.
    l0,cc,check=ops['project'](h);jax.block_until_ready(l0);check_inner(l0,check)
    assert len(cc)==COUNTS[model][1]
    setup_seconds=time.perf_counter()-start
    history=[{'phase':'Adam','update':0,'objective':float(l0),'optimizer_elapsed_seconds':0.0}]
    event('run_started',case=case,model=model,seed=seed,preflight=preflight,learning_rate=lr)
    ta=time.perf_counter();steps=0
    try:
        for steps in range(1,adam_updates+1):
            time_guard();h,opt,value,check=step(h,opt);check_inner(value,check)
            if steps%100==0 or steps==adam_updates:
                history.append({'phase':'Adam','update':steps-1,'objective':float(value),'optimizer_elapsed_seconds':time.perf_counter()-ta})
                if not preflight:event('adam_progress',case=case,model=model,seed=seed,updates=steps,loss_update=steps-1,loss=float(value))
        adam_seconds=time.perf_counter()-ta
        tv=time.perf_counter();adam_audit,coeff=audit(ops,h,enforce_gradient=preflight)
        adam_state=pack_state({k:np.asarray(v) for k,v in h.items()},coeff)
        save_npz(run/'adam_final.npz',adam_state)
        history.append({'phase':'Adam','update':adam_updates,'objective':adam_audit['objective_primary'],'optimizer_elapsed_seconds':adam_seconds})
        adam_validation_seconds=time.perf_counter()-tv

        flat,unravel=ravel_pytree(h);x0=np.asarray(flat,dtype=float).copy()
        vg=ops['reduced_vg'];cache={};counter={'actual_gradient_evaluations':0,'cache_hits':0,'invalid_trials':0}
        accepted=[]
        def evaluate(x):
            time_guard();key=hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()
            if key in cache:
                counter['cache_hits']+=1;return cache[key]
            hh=unravel(jnp.asarray(x));(v,(coef,ch)),gg=vg(hh);g,_=ravel_pytree(gg)
            counter['actual_gradient_evaluations']+=1
            try:
                check_inner(v,ch)
                if not np.isfinite(np.asarray(g)).all():raise FloatingPointError('Nonfinite gradient')
                row=(float(v),np.asarray(g,dtype=float).copy(),float(ch[0]),float(ch[1]))
            except FloatingPointError:
                counter['invalid_trials']+=1
                # An inadmissible trial cannot pass Armijo decrease; accepted states are checked independently.
                row=(1e200,np.zeros_like(x),float(ch[0]) if np.isfinite(float(ch[0])) else 0.,1e200)
            cache[key]=row;return row
        def fun(x):
            row=evaluate(x);return row[0],row[1]
        evaluate(x0)
        tl=time.perf_counter()
        def callback(x):
            v,_,rank,kkt=evaluate(x)
            if v>=1e199:raise FloatingPointError('L-BFGS accepted inadmissible trial')
            row={'phase':'L-BFGS','iteration':len(accepted)+1,'objective':v,'optimizer_elapsed_seconds':time.perf_counter()-tl,
                 'actual_gradient_evaluations':counter['actual_gradient_evaluations'],'rank_ratio':rank,'kkt_relative':kkt}
            accepted.append(row)
            if not preflight and len(accepted)%20==0:event('lbfgs_progress',case=case,model=model,seed=seed,iterations=len(accepted),loss=v)
        options=dict(LBFGS_OPTIONS);options['maxiter']=lbfgs_iterations
        result=minimize(fun,x0,method='L-BFGS-B',jac=True,callback=callback,options=options)
        lbfgs_seconds=time.perf_counter()-tl
        h=unravel(jnp.asarray(result.x))
        tv=time.perf_counter();final_audit,coeff=audit(ops,h,enforce_gradient=False)
        assert final_audit['objective_primary']<=adam_audit['objective_primary']+max(1e-12,abs(adam_audit['objective_primary'])*1e-8)
        assert int(result.nit)==len(accepted)
        save_npz(run/'fixed_final.npz',pack_state({k:np.asarray(v) for k,v in h.items()},coeff))
        final_validation_seconds=time.perf_counter()-tv
        history.extend(accepted);write_json(run/'history.json',history)
        receipt={'status':'completed_fixed_protocol' if int(result.status) in (0,1) else 'completed_with_polishing_termination',
                 'case':case,'model':model,'seed':seed,'preflight':preflight,
                 'actual_Adam_updates':adam_updates,'learning_rate':lr,'actual_LBFGS_iterations':int(result.nit),
                 'lbfgs_scipy_nfev':int(result.nfev),'lbfgs_status':int(result.status),'lbfgs_message':str(result.message),
                 'lbfgs_reported_success':bool(result.success),'lbfgs_evaluation_counts':counter,
                 'adam_audit':adam_audit,'final_audit':final_audit,
                 'setup_compilation_calibration_seconds':setup_seconds,'adam_optimizer_seconds':adam_seconds,
                 'lbfgs_optimizer_seconds':lbfgs_seconds,'adam_validation_seconds':adam_validation_seconds,
                 'final_validation_seconds':final_validation_seconds,'total_run_wall_seconds':time.perf_counter()-start,
                 'adam_sha256':sha(run/'adam_final.npz'),'final_sha256':sha(run/'fixed_final.npz'),
                 'hydraulic_source':hydraulic_source,'FEM_hydraulic_input':hydraulic_source=='fem_head','FEM_mechanical_labels_used':False,
                 'comparison_role':comparison_role,'FEM_informed_quadrature':comparison_role=='hydraulic_input_diagnostic','finished_utc':now()}
        write_json(run/'complete.json',receipt)
        event('run_complete',case=case,model=model,seed=seed,preflight=preflight,adam_seconds=adam_seconds,lbfgs_seconds=lbfgs_seconds,lbfgs_iterations=int(result.nit),status=receipt['status'])
        return receipt
    except BaseException as e:
        save_npz(run/'last_hidden_partial.npz',{k:np.asarray(v) for k,v in h.items()})
        write_json(run/'failed.json',{'exception':repr(e),'adam_updates_attempted':steps,'do_not_resume_or_overwrite':True,
            'hydraulic_source':hydraulic_source,'FEM_hydraulic_input':hydraulic_source=='fem_head','FEM_mechanical_labels_used':False,'comparison_role':comparison_role})
        raise
