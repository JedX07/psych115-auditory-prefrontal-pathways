#!/usr/bin/env python3
"""Uniform posthoc alpha .5 sensitivity for twenty existing primary-QC pools.

New outputs only; unchanged .4/.6 frozen plans and primary analysis. A completed
S029/PT/repeat1 alpha .5 run is verified and reused without touching its files.
"""
from pathlib import Path
import argparse,csv,json,os,subprocess,sys,warnings
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/psych115_alpha5_batch_mpl')
import nibabel as nib
import numpy as np

HERE=Path(__file__).resolve().parent
R=HERE.parent
OLD=R/'scilpy_2026-11-27'
BRANCH_NAMES=['targeted_gmwmi_250k_2026-11-28','targeted_gmwmi_250k_additional_2026-11-28']
CASES={'7T_s003':'SESSION_S003','7T_s017':'SESSION_S017','7T_s026':'SESSION_S026','7T_s029':'SESSION_S029','7T_s030':'SESSION_S030'}
ALPHA=.5
RUNTIME=OLD/'config/bundle_reject_outliers_protocol.frozen.json'
RUNTIME_SHA='199cf87f6d633d8c6411a5cb8bb2ac6434b968fab23b10be09f7e594f4b42ad7'
EXPECTED_HELPERS={
    OLD/'scripts/run_bundle_reject_outliers.py':'e7c5bb7b9eabb8f00f5cbd0741df0d01b697c3097b03ee50535e8a687c05efa8',
    OLD/'scripts/qc_existing_parent_streamlines.py':'e595b4982f7eee1613ecf268f69a6f22cd17d5f210508921ac1e712eaf47a8d8',
    R/'scripts/run_s003_pathway_pilot.py':'60732fd515959acd66da845d9df6f116b3bb57bf6d666253c112e96b263986a2',
    R/'anatomical_qc_2026-11-28/scripts/run_alpha_sensitivity.py':'3c306be7ba604fb8522b37e08cc3d08ee30b3f5fa7cf27dd8849c21049ad5fe6',
}
for d in [R/'scripts',OLD/'scripts',R/'anatomical_qc_2026-11-28/scripts']:sys.path.insert(0,str(d))
from run_s003_pathway_pilot import read_tck_endpoints,write_selected_tck
from run_bundle_reject_outliers import runtime_checks,reconcile_cli_output,package_versions,RELEASE_COMMIT
from qc_existing_parent_streamlines import require,sha,validate_bundle,verify_export_endpoints
from run_alpha_sensitivity import validate_partition,cli_command

def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def write_csv(p,rows):
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def inspect_run(path):
    run=Path(path).resolve();record=read(run/'run.json');spec=record['spec']
    subject,session,source,repeat=[spec[k] for k in ['subject','session','source_roi','repeat']]
    require(subject in CASES and session==CASES[subject] and source in ['PP','PT'] and repeat in [1,2] and spec['seed_test'] is False,'Unexpected run identity')
    branch=R/BRANCH_NAMES[1 if subject in ['7T_s003','7T_s017'] else 0]
    require(run==branch/f'runs/{subject}/{source}/repeat{repeat}' and Path(spec['output_directory']).resolve()==run,'Wrong branch/run path')
    planpath=branch/'config/protocol.frozen.json';plan=read(planpath)
    require(sha(planpath)==record['protocol_sha256']==(branch/'config/protocol.sha256').read_text().strip(),'Frozen plan changed')
    require({'subject':subject,'session':session} in plan['cases'] and plan['scilpy_sensitivity']['alphas']==[.4,.6],'Original case/alpha plan changed')
    require(plan['execution_authorized'] is True,'Original run not authorized')
    qcpath=run/'qc/summary.json';qc=read(qcpath)
    require(qc['status']=='COMPLETE_ANATOMICAL_GEOMETRIC_QC' and qc['pending_union']==0,'Incomplete primary QC')
    require((qc['subject'],qc['session'],qc['source'],qc['repeat'])==(subject,session,source,repeat),'QC identity mismatch')
    geometry=plan.get('geometry_protocols',{}).get(subject)
    if geometry is None:
        gp=R/f'results/{subject[3:]}_pathway_pilot_2026-11-27/frozen_protocol.json'
        geometry={'path':str(gp),'sha256':qc['input_sha256'][str(gp)]}
    require(geometry['sha256']==qc['input_sha256'][geometry['path']],'QC geometry protocol mismatch')
    geom=read(geometry['path']);require((geom['subject'],geom['session'])==(subject,session),'Geometry participant/session mismatch')
    return dict(run=run,branch=branch,record=record,spec=spec,planpath=planpath,qcpath=qcpath,qc=qc,
                subject=subject,session=session,source=source,repeat=repeat,geometry=geometry,geom=geom)

def validate_inputs(c):
    inputs={}
    def check(p,h):
        p=Path(p);require(h is not None and p.is_file() and sha(p)==h,'Input changed: '+str(p));inputs[str(p)]=h;return p
    for p in [c['run']/'run.json',c['planpath'],c['qcpath']]:inputs[str(p)]=sha(p)
    for p,h in c['qc']['input_sha256'].items():check(p,h)
    for name in ['retained_full_parents.tck','retained_ids.npy','pairs_capture_2mm.npz']:
        p=c['run']/'qc'/name;check(p,c['qc']['output_sha256'][str(p)])
    check(c['geometry']['path'],c['geometry']['sha256'])
    check(c['geom']['input_files']['dk_annotation']['path'],c['geom']['input_files']['dk_annotation']['sha256'])
    check(c['spec']['inputs']['reference']['path'],c['spec']['inputs']['reference']['sha256'])
    check(RUNTIME,RUNTIME_SHA);runtime=read(RUNTIME)
    for p,h in {**EXPECTED_HELPERS,**runtime['source_sha256'],**runtime['dependency_binary_or_source_sha256']}.items():check(p,h)
    olddriver=c['branch']/'scripts/run_scilpy_sensitivity.py'
    check(olddriver,'8a746d787a242adaec364e94a0f2479c5582ea59e85e910312291184ded79007')
    for a in [.4,.6]:
        d=c['run']/f'scilpy_alpha_0p{int(a*10)}';s=read(d/'summary.json')
        require((s['subject'],s['session'],s['source'],s['repeat'],s['alpha'])==(c['subject'],c['session'],c['source'],c['repeat'],a),'Prior filter identity mismatch')
        require(s['status']=='COMPLETE_POST_ANATOMICAL_QC_SCILPY_SENSITIVITY' and s['anatomical_QC_applied_first'] is True,'Prior sensitivity incomplete')
        inputs[str(d/'summary.json')]=sha(d/'summary.json')
        for p,h in s['output_sha256'].items():check(p,h)
    return inputs,runtime

def load_originals(c):
    run=c['run'];ids=np.load(run/'qc/retained_ids.npy',allow_pickle=False)
    loaded=nib.streamlines.load(str(run/'qc/retained_full_parents.tck'),lazy_load=False).tractogram
    require(np.array_equal(loaded.affine_to_rasmm,np.eye(4)),'QC coordinates not scanner RAS')
    tracks=loaded.streamlines;validate_bundle(tracks,ids)
    require(np.array_equal(ids,np.sort(ids)) and len(ids)==c['qc']['captures']['2']['retained'],'QC ID order/count mismatch')
    ep,starts,stops,data,tckinfo=read_tck_endpoints(run/'tracks.tck')
    require(np.all(ids<len(starts)),'Run-local ID outside original tractogram')
    original=[np.array(data[starts[i]:stops[i]]) for i in ids]
    require(all(np.array_equal(t,o) for t,o in zip(tracks,original)),'QC full parents differ from original tracking')
    with np.load(run/'qc/pairs_capture_2mm.npz',allow_pickle=False) as z:pairs={k:z[k] for k in z.files}
    verify_export_endpoints(tracks,ids,pairs,{'PP':1,'PT':2}[c['source']])
    return ids,tracks,original,data,starts,stops,pairs

def verify_completed(c,ids,original,directory):
    s=read(directory/'summary.json')
    require(s['status']=='COMPLETE_POST_ANATOMICAL_QC_SCILPY_SENSITIVITY' and s['alpha']==.5 and s['input_count']==len(ids),'Existing alpha .5 result incompatible')
    require((s['subject'],s['session'],s['source'],s['repeat'])==(c['subject'],c['session'],c['source'],c['repeat']),'Existing alpha .5 identity mismatch')
    require(s['anatomical_QC_applied_first'] is True and s['primary_results_modified'] is False and s['prespecified_in_original_protocol'] is False,'Unexpected existing sensitivity scope')
    for p,h in s['output_sha256'].items():require(sha(p)==h,'Existing alpha .5 output changed: '+p)
    for p,h in s['input_sha256'].items():require(sha(p)==h,'Existing alpha .5 input changed: '+p)
    accepted=np.load(directory/'accepted_ids.npy',allow_pickle=False);rejected=np.load(directory/'rejected_ids.npy',allow_pickle=False)
    require(len(accepted)==s['retained_count'] and len(rejected)==s['rejected_count'],'Existing alpha .5 count mismatch')
    require(np.array_equal(np.sort(np.r_[accepted,rejected]),ids),'Alpha .5 does not partition primary IDs')
    lookup=dict(zip(map(int,ids),original))
    for label,selected in [('retained',accepted),('rejected',rejected)]:
        require(np.array_equal(selected,np.sort(selected)),'Export ID order changed')
        t=nib.streamlines.load(str(directory/f'{label}_full_parents.tck'),lazy_load=False).streamlines
        require(len(t)==len(selected) and all(np.array_equal(x,lookup[int(i)]) for x,i in zip(t,selected)),'Alpha .5 full-parent coordinates differ')
    return s

def worker(path):
    config=read(HERE/'batch_config.json');require(sha(HERE/'batch_config.json')==(HERE/'batch_config.sha256').read_text().strip(),'Batch config changed')
    require(config['script_sha256']==sha(__file__),'Batch driver changed')
    require(str(Path(path).resolve()) in config['run_directories'],'Run outside fixed batch')
    c=inspect_run(path);run=c['run'];spec=c['spec'];sid=spec['run_id'];audit=HERE/'runs'/sid
    require(not audit.exists(),'Refuse to overwrite per-run execution records');audit.mkdir(parents=True)
    inputs,runtime=validate_inputs(c)
    backend=runtime_checks(runtime)
    ids,tracks,original,data,starts,stops,pairs=load_originals(c)
    out=run/'scilpy_alpha_0p5'
    if out.exists():
        require(str(out) in config['verified_existing_output_directories'],'Unexpected existing alpha .5 directory')
        s=verify_completed(c,ids,original,out)
        # Independently confirm the previously computed .5 membership from its
        # recorded per-parent score table, without rerunning or modifying it.
        with (out/'classification.csv').open() as f:old=list(csv.DictReader(f))
        require(len(old)==len(ids) and [int(x['run_local_parent_id']) for x in old]==list(ids),'Existing .5 score ID mismatch')
        expected=ids[np.array([float(x['hierarchy_depth_score']) for x in old])>=ALPHA]
        require(np.array_equal(expected,np.load(out/'accepted_ids.npy')),'Existing .5 scores disagree with IDs')
        result={'status':'COMPLETE_REUSED_VERIFIED','subject':c['subject'],'session':c['session'],'source':c['source'],'repeat':c['repeat'],
                'input_count':len(ids),'retained_count':s['retained_count'],'rejected_count':s['rejected_count'],
                'output_summary':str(out/'summary.json'),'output_summary_sha256':sha(out/'summary.json'),
                'original_output_modified':False,'exact_full_original_parent_exports':True,'new_CLI_executed':False,'input_sha256':inputs}
        write(audit/'completion.json',result);print(json.dumps(result),flush=True);return
    require(str(out) not in config['verified_existing_output_directories'],'Verified existing output disappeared')
    extents=np.ptp(np.concatenate(original,axis=0).astype(float),axis=0);initial=float(extents.min()/2)
    require(len(ids)>10 and initial>=.5,'Non-estimable hierarchy input; do not alter algorithm')
    manifest={'created_utc':now(),'run_id':sid,'subject':c['subject'],'session':c['session'],'source':c['source'],'repeat':c['repeat'],
        'alpha':ALPHA,'input_sha256':inputs,'protocol_sha256':sha(c['planpath']),
        'batch_config_path':str(HERE/'batch_config.json'),'batch_config_sha256':sha(HERE/'batch_config.json'),
        'script_sha256':sha(__file__),'software_versions':package_versions(),'release_commit':RELEASE_COMMIT,
        'dependency_constraint_exception':runtime.get('dependency_constraint_exception'),
        'selection_timing':'POSTHOC_UNIFORM_ALPHA_AFTER_S029_PT_REPEAT1_ALPHA_0P5_INSPECTION',
        'prespecified_in_original_protocol':False,'purpose':'Fixed alpha .5 uniformly applied to all five participants, both sources and repeats; separate exploratory sensitivity, not threshold optimization or new primary.'}
    out.mkdir();write(out/'execution_manifest.json',manifest);write(audit/'started.json',manifest)
    with warnings.catch_warnings(record=True) as hw:
        warnings.simplefilter('always');scores=backend.outliers_removal_using_hierarchical_quickbundles(tracks)
    with warnings.catch_warnings(record=True) as bw:
        warnings.simplefilter('always');outliers,inliers=backend.remove_outliers_qb(tracks,ALPHA)
    validate_partition(scores,outliers,inliers,ALPHA,len(ids))
    require(all(np.array_equal(t,o) for t,o in zip(tracks,original)),'Backend changed source coordinates')
    replay={}
    for a in [.4,.6]:
        old=np.load(run/f'scilpy_alpha_0p{int(a*10)}'/'accepted_ids.npy',allow_pickle=False)
        require(np.array_equal(ids[scores>=a],old),'Fresh hierarchy differs from prior .4/.6 partition')
        replay[str(a)]={'retained_count':len(old),'exact_ID_partition_reproduced':True}
    cli_keep=out/'official_CLI_retained.tck';cli_drop=out/'official_CLI_rejected.tck'
    command=cli_command(run/'qc/retained_full_parents.tck',Path(spec['inputs']['reference']['path']),cli_keep,cli_drop,ALPHA)
    write(audit/'CLI_started.json',{'started_utc':now(),'command':command})
    proc=subprocess.run(command,capture_output=True,text=True,timeout=600,check=False)
    with (out/'official_CLI.log').open('x') as f:f.write('COMMAND_ARGUMENTS='+json.dumps(command)+'\nSTDOUT\n'+proc.stdout+'\nSTDERR\n'+proc.stderr)
    require(proc.returncode==0,'Official CLI failed')
    require(json.loads(proc.stdout)=={'streamline_count_before_filtering':len(ids),'streamline_count_after_filtering':len(inliers)},'CLI and backend counts disagree')
    reconciliation={}
    for label,indices,clipath in [('retained',inliers,cli_keep),('rejected',outliers,cli_drop)]:
        reconciliation[label]=reconcile_cli_output(clipath,original,indices)
        write_selected_tck(out/f'{label}_full_parents.tck',data,starts,stops,ids[indices])
        np.save(out/('accepted_ids.npy' if label=='retained' else 'rejected_ids.npy'),ids[indices])
        restored=nib.streamlines.load(str(out/f'{label}_full_parents.tck'),lazy_load=False).streamlines
        require(len(restored)==len(indices) and all(np.array_equal(t,original[int(i)]) for t,i in zip(restored,indices)),'Exact full-parent export failed')
    with (out/'classification.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['run_id','run_local_parent_id','qc_local_index','hierarchy_depth_score','alpha','classification'])
        w.writerows([sid,int(parent),i,float(scores[i]),ALPHA,'retained' if scores[i]>=ALPHA else 'rejected'] for i,parent in enumerate(ids))
    s={**manifest,'status':'COMPLETE_POST_ANATOMICAL_QC_SCILPY_SENSITIVITY','input_count':len(ids),
       'input_run_local_parent_ids':ids.tolist(),'anatomical_QC_applied_first':True,'primary_results_modified':False,'retention_is_anatomical_truth':False,
       'retained_count':len(inliers),'rejected_count':len(outliers),'retained_run_local_parent_ids':ids[inliers].tolist(),'rejected_run_local_parent_ids':ids[outliers].tolist(),
       'accepted_ids_path':str(out/'accepted_ids.npy'),'rejected_ids_path':str(out/'rejected_ids.npy'),'retained_full_parents_path':str(out/'retained_full_parents.tck'),
       'initial_QB_threshold_mm':initial,'bbox_axis_extents_mm':extents.tolist(),'hierarchy_warnings':[str(x.message) for x in hw],'backend_warnings':[str(x.message) for x in bw],
       'CLI_executed':True,'CLI_exit_code':proc.returncode,'CLI_command':command,'CLI_coordinate_reconciliation':reconciliation,
       'prior_alpha_partition_replay':replay,'score_min':float(np.min(scores)),'score_max':float(np.max(scores)),
       'complete_disjoint_ID_partition':True,'exact_full_original_parent_exports':True}
    require(all(sha(p)==h for p,h in inputs.items()),'Input changed during worker')
    s['output_sha256']={str(p):sha(p) for p in out.iterdir() if p.is_file()};write(out/'summary.json',s)
    verify_completed(c,ids,original,out)
    result={'status':'COMPLETE_NEW_ALPHA_0P5','subject':c['subject'],'session':c['session'],'source':c['source'],'repeat':c['repeat'],
            'input_count':len(ids),'retained_count':len(inliers),'rejected_count':len(outliers),'output_summary':str(out/'summary.json'),'output_summary_sha256':sha(out/'summary.json'),
            'exact_full_original_parent_exports':True,'new_CLI_executed':True,'input_sha256':inputs}
    write(audit/'completion.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='input_sha256'}),flush=True)

def aggregate(paths):
    rows=[];counts=[];summaries=[];output_hashes={}
    dk_names=['caudalmiddlefrontal','rostralmiddlefrontal','parsopercularis','parstriangularis','parsorbitalis']
    for path in paths:
        c=inspect_run(path);run=c['run'];q=run/'qc/pairs_capture_2mm.npz';pairs=np.load(q,allow_pickle=False)
        dk,_,names=nib.freesurfer.read_annot(c['geom']['input_files']['dk_annotation']['path']);names=[x.decode() for x in names]
        by_id={int(i):names[dk[v]] for i,v in zip(pairs['streamline_id'],pairs['target_vertex'])}
        qc_ids=np.load(run/'qc/retained_ids.npy',allow_pickle=False)
        base={'subject':c['subject'],'session':c['session'],'source':c['source'],'repeat':c['repeat'],'branch':c['branch'].name}
        alpha_sets={}
        for a in [None,.4,.5,.6]:
            ids=qc_ids if a is None else np.load(run/f'scilpy_alpha_{str(a).replace(".","p")}'/'accepted_ids.npy',allow_pickle=False)
            if a is not None:alpha_sets[a]=set(map(int,ids))
            row={**base,'condition':'anatomical_QC_only' if a is None else f'scilpy_alpha_{a}','alpha':'' if a is None else a,
                 'primary_count':len(qc_ids),'retained_count':len(ids),'rejected_count':len(qc_ids)-len(ids),
                 **{k:sum(by_id[int(i)]==k for i in ids) for k in dk_names}}
            row['MFG']=row[dk_names[0]]+row[dk_names[1]];row['IFG']=sum(row[k] for k in dk_names[2:]);require(row['MFG']+row['IFG']==len(ids),'Missing endpoint parcel')
            rows.append(row)
        require(alpha_sets[.6]<=alpha_sets[.5]<=alpha_sets[.4],'Alpha sets not nested')
        summarypath=run/'scilpy_alpha_0p5/summary.json';s=read(summarypath);summaries.append(str(summarypath))
        counts.append({**base,'primary_count':len(qc_ids),'alpha0p4_retained':len(alpha_sets[.4]),'alpha0p5_retained':len(alpha_sets[.5]),'alpha0p6_retained':len(alpha_sets[.6]),
                       'alpha0p5_rejected':len(qc_ids)-len(alpha_sets[.5]),'alpha0p5_summary':str(summarypath)})
        output_hashes[str(summarypath)]=sha(summarypath);output_hashes.update(s['output_sha256'])
    require(len(rows)==80 and len(counts)==20,'Aggregate scope incomplete')
    write_csv(HERE/'endpoint_comparison_all_conditions.csv',rows);write_csv(HERE/'alpha0p5_counts_all_runs.csv',counts)
    write(HERE/'endpoint_comparison_all_conditions.json',{'rows':rows,'units':'Counts of reconstructed full-parent streamlines, descriptive only; not axons, connectivity strength, or independent participant observations.',
        'alpha0p6_subset_0p5_subset_0p4_in_all20':True,'primary_metrics_recomputed':False,'posthoc_fixed_uniform_alpha0p5':True})
    return counts,output_hashes

def batch():
    require(Path(sys.executable).parent==OLD/'software/env/bin','Use pinned scilpy environment')
    require(not (HERE/'batch_config.json').exists(),'Refuse to overwrite existing batch config/execution')
    runtime=read(RUNTIME);require(sha(RUNTIME)==RUNTIME_SHA,'Runtime protocol changed');runtime_checks(runtime)
    paths=[]
    for subject in sorted(CASES):
        branch=R/BRANCH_NAMES[1 if subject in ['7T_s003','7T_s017'] else 0]
        for source in ['PP','PT']:
            for repeat in [1,2]:paths.append(branch/f'runs/{subject}/{source}/repeat{repeat}')
    cases=[inspect_run(p) for p in paths];require(len(cases)==20,'Wrong batch size')
    existing=[p/'scilpy_alpha_0p5' for p in paths if (p/'scilpy_alpha_0p5').exists()]
    require(existing==[R/BRANCH_NAMES[0]/'runs/7T_s029/PT/repeat1/scilpy_alpha_0p5'],'Unexpected existing alpha .5 branches')
    preserved={}
    folders=[*paths,R/'scilpy_followup_alpha_0p5_2026-11-30',R/'synthesis_five_participants_2026-11-30']
    for branchname in BRANCH_NAMES:
        branch=R/branchname
        folders.extend(branch/name for name in ['config','comparison_primary','comparison_scilpy','convergence_primary','descriptive_endpoint_locations'])
    for folder in folders:
        require(folder.is_dir(),'Missing preservation directory: '+str(folder))
        for p in sorted(folder.rglob('*')):
            if p.is_file():preserved[str(p)]=sha(p)
    for c in cases:
        for p,h in c['qc']['input_sha256'].items():
            actual=preserved.get(p) or sha(p);require(actual==h,'Original QC input mismatch: '+p);preserved[p]=actual
    for p,h in {str(RUNTIME):RUNTIME_SHA,**{str(p):h for p,h in EXPECTED_HELPERS.items()},**runtime['source_sha256'],**runtime['dependency_binary_or_source_sha256']}.items():
        require(sha(p)==h,'Runtime/helper changed: '+p);preserved[p]=h
    write(HERE/'preservation_before.json',{'created_utc':now(),'sha256':preserved})
    config={'status':'RECORDED_BEFORE_UNIFORM_POSTHOC_ALPHA0P5_BATCH','created_utc':now(),'execution_authorized':True,
        'authorization':'User explicitly requested alpha .5 for PP and PT across all five participants; both existing repeats are included uniformly. Primary remains unchanged.',
        'selection_timing':'POSTHOC_AFTER_S029_PT_REPEAT1_ALPHA0P5_AND_OTHER_ALPHA_OUTCOMES_WERE_KNOWN',
        'alpha':ALPHA,'prespecified_in_original_protocol':False,'original_prespecified_alphas':[.4,.6],
        'new_primary':False,'threshold_optimization':False,'same_alpha_for_every_pool':True,
        'cases':CASES,'sources':['PP','PT'],'repeats':[1,2],'run_directories':list(map(str,paths)),
        'verified_existing_output_directories':list(map(str,existing)),'expected_new_runs':19,'expected_total_runs':20,
        'isolated_parallel_workers':2,'script_sha256':sha(__file__),'software_versions':package_versions(),'release_commit':RELEASE_COMMIT,
        'runtime_protocol':str(RUNTIME),'runtime_protocol_sha256':RUNTIME_SHA,'dependency_constraint_exception':runtime.get('dependency_constraint_exception'),
        'method':{**runtime['method'],'alpha':ALPHA,'outlier_rule':'finite hierarchy score <0.5; retained >=0.5'},
        'source_order_and_coordinates':'Original primary-QC parent order and complete original coordinates; never smooth, crop, or retune by participant.',
        'primary_metrics_recomputed':False,'interpretation':'Exploratory sensitivity applied uniformly after reviewing one selected case; report every result, no anatomical-truth or optimal-threshold claim.'}
    write(HERE/'batch_config.json',config);(HERE/'batch_config.sha256').write_text(sha(HERE/'batch_config.json')+'\n')
    (HERE/'worker_logs').mkdir();(HERE/'runs').mkdir()
    print(f'PREFLIGHT COMPLETE: {len(preserved)} existing files snapshotted; 19 new runs plus 1 verified reuse; two isolated workers.',flush=True)
    def launch(p):
        sid=read(p/'run.json')['spec']['run_id'];cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--worker',str(p)]
        with (HERE/'worker_logs'/f'{sid}.log').open('x') as f:proc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=1800,check=False)
        return sid,proc.returncode
    done=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(launch,p):p for p in paths}
        for f in as_completed(futures):
            sid,code=f.result();entry={'run_id':sid,'return_code':code,'finished_utc':now()};done.append(entry)
            with (HERE/'progress.jsonl').open('a') as out:out.write(json.dumps(entry)+'\n')
            if code==0:
                c=read(HERE/'runs'/sid/'completion.json')
                print(f'{len(done)}/20 {sid}: {c["status"]}, {c["retained_count"]}/{c["input_count"]} retained',flush=True)
            else:print(f'{len(done)}/20 {sid}: FAILED; see worker log',flush=True)
    require(all(x['return_code']==0 for x in done) and len(done)==20,'One or more workers failed; originals and partial diagnostic outputs preserved')
    counts,outputs=aggregate(paths)
    changed=[p for p,h in preserved.items() if not Path(p).is_file() or sha(p)!=h]
    require(not changed,'Pre-existing file changed during batch')
    write(HERE/'preservation_after.json',{'completed_utc':now(),'existing_files_checked':len(preserved),'mismatches':changed,'all_existing_files_unchanged':True})
    write(HERE/'completion.json',{'status':'COMPLETE_UNIFORM_EXPLORATORY_ALPHA0P5_ALL_FIVE','completed_utc':now(),
        'total_runs':20,'new_CLI_runs':19,'verified_reused_runs':1,'all_full_original_parent_exports_exact':True,
        'posthoc_not_prespecified':True,'primary_results_modified':False,'existing_files_preserved':len(preserved),
        'run_counts':counts,'output_sha256':outputs,'batch_config_sha256':sha(HERE/'batch_config.json')})
    print(json.dumps({'status':'COMPLETE','runs':20,'new':19,'reused':1,'existing_files_preserved':len(preserved),'total_primary_paths':sum(x['primary_count'] for x in counts),'total_alpha0p5_retained':sum(x['alpha0p5_retained'] for x in counts)},indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',type=Path);args=parser.parse_args()
    if args.worker:worker(args.worker)
    else:batch()
