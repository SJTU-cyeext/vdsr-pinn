"""Recompute the paper's main tables and hydraulic-input comparison from fixed models."""
from pathlib import Path
import csv,json,time
import numpy as np
from .problem import MODELS,lfs,hydraulic_loads,GRAVITY
from .fields import evaluate,reconstruct_stress
from .checkpoints import load_checkpoint,write_json
from .assessment import stress_error,displacement_error,low_lfs_region,mean_sd,paired_interval,boundary_balance
from .config import verify_data

STATES=('pre_storm','mid_storm','end_storm')
TIMES={'pre_storm':0.,'mid_storm':7.5,'end_storm':15.}
SEEDS=range(3101,3106)

def load_npz(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def predict_arrays(model,state,samples,readouts=False,chunk_size=8192):
    n=len(samples['points_m']);result={'u_m':np.empty((n,2)),'total_stress_Pa':np.empty((n,3)),'LFS':np.empty(n)}
    if readouts and model=='vdsr':
        for k in ('sigma_K_Pa','sigma_S_Pa','sigma_M_Pa'):result[k]=np.empty((n,3))
    if readouts and model=='stress_displacement':result['control_stress_Pa']=np.empty((n,3))
    for start in range(0,n,chunk_size):
        sl=slice(start,start+chunk_size)
        v=evaluate(model,state,samples['points_m'][sl],samples['sides'][sl],samples['B_pa'][sl],samples['sigma_g_zz_pa'][sl])
        if 'control_stress_Pa' in result:v['control_stress_Pa']=reconstruct_stress(v['strain'],v['sigma_N_Pa'],samples['B_pa'][sl],samples['points_m'][sl])
        for k in result:result[k][sl]=v[k]
    return result

def csvfile(path,rows):
    with path.open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def reproduce(data_root,output):
    start=time.perf_counter();data_root=Path(data_root);output=Path(output)
    if output.exists():raise FileExistsError('Choose a new output directory')
    verified=verify_data(data_root);output.mkdir(parents=True,exist_ok=False)
    samples={s:load_npz(data_root/'evaluation/main'/(s+'.npz')) for s in STATES}
    refs={(s,k):load_npz(data_root/'references'/k/(s+'.npz')) for s in STATES for k in ('same_head_fem','full_fem')}
    whole={s:load_npz(data_root/'training/main'/(s+'_audit.npz')) for s in STATES}
    whole_refs={(s,k):load_npz(data_root/'references'/k/(s+'_whole.npz')) for s in STATES for k in ('same_head_fem','full_fem')}
    boundary={s:load_npz(data_root/'evaluation/boundary'/(s+'.npz')) for s in STATES}
    rows=[];increment_rows=[];readout_rows=[];control_rows=[];boundary_rows=[];head_rows=[]
    for state in STATES:
        for region,sample,reference,weight_key in [('investigation',samples[state],refs[state,'full_fem'],'weights_m2'),('whole',whole[state],whole_refs[state,'full_fem'],'area_weights_m2')]:
            w=sample[weight_key];a=sample['head_m'];b=reference['head_m']
            head_rows.append({'time_h':TIMES[state],'region':region,'head_relative_L2_percent':float(100*np.sqrt(np.dot(w,(a-b)**2)/np.dot(w,b*b)))})
    for model in MODELS:
        for seed in SEEDS:
            initial=None
            for state in STATES:
                sample=samples[state];w=sample['weights_m2'];mask=sample['depth_m']<.5
                parameters=load_checkpoint(data_root/'checkpoints/main'/state/model/f'seed{seed}.npz',model)
                pred=predict_arrays(model,parameters,sample,readouts=True)
                wp=predict_arrays(model,parameters,whole[state]);bd=boundary[state]
                bp=predict_arrays(model,parameters,bd)
                body=np.array([0.,-GRAVITY*np.dot(whole[state]['area_weights_m2'],hydraulic_loads(whole[state]['head_m'],whole[state]['sides'])['rho_kg_m3'])])
                boundary_rows.append({'time_h':TIMES[state],'state':state,'model':model,'seed':seed,**boundary_balance(bp['total_stress_Pa'],bd,body)})
                if state=='pre_storm':initial={k:pred[k] for k in ('u_m','total_stress_Pa')}
                for kind in ('same_head_fem','full_fem'):
                    ref=refs[state,kind]
                    rows.append({'time_h':TIMES[state],'state':state,'model':model,'seed':seed,'reference':kind,
                        'shallow_stress_error_percent':100*stress_error(pred['total_stress_Pa'][mask],ref['total_stress_Pa'][mask],w[mask]),
                        'investigation_stress_error_percent':100*stress_error(pred['total_stress_Pa'],ref['total_stress_Pa'],w),
                        'whole_stress_error_percent':100*stress_error(wp['total_stress_Pa'],whole_refs[state,kind]['total_stress_Pa'],whole[state]['area_weights_m2']),
                        **low_lfs_region(pred['LFS'],ref['LFS'],w)})
                if state!='pre_storm':
                    ref=refs[state,'same_head_fem'];r0=refs['pre_storm','same_head_fem']
                    increment_rows.append({'time_h':TIMES[state],'state':state,'model':model,'seed':seed,
                        'stress_increment_error_percent':100*stress_error(pred['total_stress_Pa']-initial['total_stress_Pa'],ref['total_stress_Pa']-r0['total_stress_Pa'],w),
                        'displacement_increment_error_percent':100*displacement_error(pred['u_m']-initial['u_m'],ref['u_m']-r0['u_m'],w)})
                if model=='vdsr':
                    for name,key in [('K','sigma_K_Pa'),('S','sigma_S_Pa'),('M','sigma_M_Pa'),('R','total_stress_Pa')]:
                        lf=lfs(pred[key],sample['B_pa'],sample['sides']);ref=refs[state,'same_head_fem']
                        readout_rows.append({'time_h':TIMES[state],'state':state,'seed':seed,'readout':name,
                            'shallow_stress_error_percent':100*stress_error(pred[key][mask],ref['total_stress_Pa'][mask],w[mask]),
                            **low_lfs_region(lf,ref['LFS'],w)})
                if model=='stress_displacement' and state!='pre_storm':
                    ref=refs[state,'same_head_fem'];lf=lfs(pred['control_stress_Pa'],sample['B_pa'],sample['sides'])
                    control_rows.append({'time_h':TIMES[state],'seed':seed,'direct_IoU':low_lfs_region(pred['LFS'],ref['LFS'],w)['IoU'],
                        'reconstructed_IoU':low_lfs_region(lf,ref['LFS'],w)['IoU']})
            print(f'Reproduced principal fields: {model}, seed {seed}',flush=True)
    accuracy=[];increments=[]
    for state in STATES:
        for model in MODELS:
            row={'time_h':TIMES[state],'model':model}
            for kind in ('same_head_fem','full_fem'):
                selected=[r for r in rows if (r['state'],r['model'],r['reference'])==(state,model,kind)]
                for metric in ('shallow_stress_error_percent','IoU'):
                    summary=mean_sd([r[metric] for r in selected]);row[f'{kind}_{metric}_mean']=summary['mean'];row[f'{kind}_{metric}_sd']=summary['sample_sd']
            accuracy.append(row)
            if state!='pre_storm':
                selected=[r for r in increment_rows if (r['state'],r['model'])==(state,model)];row={'time_h':TIMES[state],'model':model}
                for metric in ('stress_increment_error_percent','displacement_increment_error_percent'):
                    summary=mean_sd([r[metric] for r in selected]);row[metric+'_mean']=summary['mean'];row[metric+'_sd']=summary['sample_sd']
                increments.append(row)
    paired=[]
    paired_samples={'pinn_head':samples['end_storm'],'fem_head':load_npz(data_root/'evaluation/paired/fem_head.npz')}
    ref=refs['end_storm','full_fem']
    for source,sample in paired_samples.items():
        w=sample['weights_m2']
        for model in MODELS:
            for seed in SEEDS:
                parameters=load_checkpoint(data_root/'checkpoints/paired'/source/model/f'seed{seed}.npz',model)
                pred=predict_arrays(model,parameters,sample,readouts=model=='vdsr')
                candidates=[('reported',pred['total_stress_Pa'])]
                if model=='vdsr':candidates.append(('potential',pred['sigma_S_Pa']))
                for readout,stress in candidates:
                    lf=lfs(stress,sample['B_pa'],sample['sides'])
                    paired.append({'hydraulic_source':source,'model':model,'seed':seed,'readout':readout,
                        'investigation_stress_error_percent':100*stress_error(stress,ref['total_stress_Pa'],w),
                        **low_lfs_region(lf,ref['LFS'],w)})
            print(f'Reproduced hydraulic-input comparison: {source}, {model}',flush=True)
    for name,data in [('table_accuracy.csv',accuracy),('table_increments.csv',increments),('main_per_seed.csv',rows),
                      ('rain_increments_per_seed.csv',increment_rows),('same_network_readouts.csv',readout_rows),
                      ('direct_stress_reconstruction.csv',control_rows),('hydraulic_input_per_seed.csv',paired)]:csvfile(output/name,data)
    csvfile(output/'boundary_balance_per_seed.csv',boundary_rows);csvfile(output/'hydraulic_head_errors.csv',head_rows)
    intervals=[]
    for state in ('mid_storm','end_storm'):
        values=lambda m:[r['IoU'] for r in rows if (r['state'],r['model'],r['reference'])==(state,m,'same_head_fem')]
        intervals.append({'state':state,'difference':'VDSR minus displacement',**paired_interval(values('vdsr'),values('displacement'))})
    write_json(output/'paired_intervals.json',intervals)
    result={**verified,'principal_models':45,'hydraulic_input_models':30,'output_directory':str(output),'wall_seconds':time.perf_counter()-start,
            'training_updates':0,'FEM_solves':0,'reference':'same-head and full-FEM results kept separate'}
    write_json(output/'complete.json',result)
    return result
