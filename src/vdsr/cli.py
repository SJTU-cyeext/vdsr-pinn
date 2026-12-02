"""Command-line entry points; imports/help do not start a solver."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .problem import MAIN,MODELS
from .checkpoints import load_checkpoint,save_npz
from .fields import evaluate

def predict_file(model,checkpoint,samples,output,chunk_size=4096):
    state=load_checkpoint(checkpoint,model)
    with np.load(samples,allow_pickle=False) as f:data={k:f[k] for k in f.files}
    required={'points_m','sides','B_pa','sigma_g_zz_pa'}
    if not required<=set(data):raise ValueError('Sample file lacks physical points, sides or loads')
    n=len(data['points_m']);result={'u_m':np.empty((n,2)),'total_stress_Pa':np.empty((n,3)),'LFS':np.empty(n)}
    for start in range(0,n,chunk_size):
        sl=slice(start,start+chunk_size)
        v=evaluate(model,state,data['points_m'][sl],data['sides'][sl],data['B_pa'][sl],data['sigma_g_zz_pa'][sl])
        for k in result:result[k][sl]=v[k]
    for k in ('points_m','sides','weights_m2','depth_m'):
        if k in data:result[k]=data[k]
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    save_npz(output,result)
    return {'points':n,'output':str(output)}

def main(argv=None):
    parser=argparse.ArgumentParser(prog='vdsr',description='VDSR-PINN layered-slope mechanics and local stability')
    commands=parser.add_subparsers(dest='command',required=True)
    check=commands.add_parser('check-data',help='Verify the companion data manifest')
    check.add_argument('--data-root',type=Path,required=True)
    pred=commands.add_parser('predict',help='Evaluate a fixed mechanical checkpoint on supplied physical samples')
    pred.add_argument('--model',choices=MODELS,required=True);pred.add_argument('--checkpoint',type=Path,required=True)
    pred.add_argument('--samples',type=Path,required=True);pred.add_argument('--output',type=Path,required=True)
    pred.add_argument('--chunk-size',type=int,default=4096)
    train=commands.add_parser('train',help='Train one independently initialized mechanical model')
    train.add_argument('--config',type=Path,required=True);train.add_argument('--data-root',type=Path,required=True)
    train.add_argument('--output',type=Path,required=True);train.add_argument('--allow-diagnostic',action='store_true',help='Allow the separate FEM-assisted hydraulic-input comparison')
    train.add_argument('--seed',type=int,help='Override the initialization seed')
    hydro=commands.add_parser('hydraulic',help='Evaluate the supplied frozen hydraulic models')
    hydro.add_argument('--models',type=Path,required=True);hydro.add_argument('--samples',type=Path,required=True)
    hydro.add_argument('--stage',choices=['antecedent','storm'],default='storm');hydro.add_argument('--tau',type=float,default=1.)
    hydro.add_argument('--output',type=Path,required=True)
    repro=commands.add_parser('reproduce',help='Recompute reported main-case tables from supplied checkpoints')
    repro.add_argument('--data-root',type=Path,required=True);repro.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.command=='check-data':
        from .config import verify_data
        result=verify_data(args.data_root)
    elif args.command=='predict':
        if args.chunk_size<1:parser.error('chunk-size must be positive')
        result=predict_file(args.model,args.checkpoint,args.samples,args.output,args.chunk_size)
    elif args.command=='hydraulic':
        from .hydraulics import HydraulicModel
        with np.load(args.samples,allow_pickle=False) as f:points=f['points_m'];sides=f['sides']
        result=HydraulicModel(args.models).predict(points,sides,args.tau,args.stage)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        save_npz(args.output,{'points_m':points,'sides':sides,**result});result={'output':str(args.output),'points':len(points)}
    elif args.command=='reproduce':
        from .reproduce import reproduce
        result=reproduce(args.data_root,args.output)
    else:
        from dataclasses import replace
        from .config import RunConfig,load_quadrature,validate_run_inputs
        cfg=RunConfig.read(args.config)
        if args.seed is not None:
            if args.seed<0:parser.error('seed must be nonnegative')
            cfg=replace(cfg,seed=args.seed)
        if cfg.comparison_role=='hydraulic_input_diagnostic' and not args.allow_diagnostic:parser.error('This comparison uses FEM-informed quadrature; add --allow-diagnostic explicitly')
        if args.output.exists():raise FileExistsError('Output already exists; existing runs are never resumed or overwritten')
        validate_run_inputs(cfg,args.data_root)
        primary=load_quadrature(args.data_root/cfg.primary);audit=load_quadrature(args.data_root/cfg.audit)
        import jax
        jax.config.update('jax_enable_x64',True);jax.config.update('jax_default_matmul_precision','highest')
        from .operators import make_ops
        from .training import train_one
        ops=make_ops(cfg.model,primary,audit,MAIN)
        result=train_one(args.output,cfg.case,cfg.model,cfg.seed,ops,cfg.adam_updates,cfg.lbfgs_iterations,time.perf_counter()+cfg.wall_seconds,
                         hydraulic_source=cfg.hydraulic_source,comparison_role=cfg.comparison_role)
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
