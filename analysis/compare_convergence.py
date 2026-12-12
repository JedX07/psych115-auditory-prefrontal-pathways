#!/path/to/home/fsl/bin/python3
"""Nested accepted-path count convergence across independent targeted repeats.

Subsets are accepted pathways, never prefixes of attempted seeds. All outputs are
new; no pilot tracks or measured values are pooled into the expanded condition.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, sys
from datetime import datetime, timezone
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
import compare_repeats as backend

B=Path(__file__).resolve().parents[1]
PILOT=B.parent/'targeted_gmwmi_pilot_2026-11-28'
LADDER=(20,50,100,200,400)
ORDER=((1,'PP'),(1,'PT'),(2,'PP'),(2,'PT'))
FLOOR,DRAWS,SEED=20,200,115
SOURCE_ONLY_ADDENDUM_SHA='614f7ed1da816783e995e08810905661e93e65db8f17558148593d0fac7a8df5'

def load_groups(module, manifest_path, checked):
    """Retain all original run/phase/ID guards and source/target geometry checks."""
    for p,h in module.HELPERS.items():module.checked_path({'path':str(p),'sha256':h},checked)
    planpath=module.checked_path(module.BRANCH/'config/protocol.frozen.json',checked)
    digest=checked[str(planpath)]
    module.require(digest==(module.BRANCH/'config/protocol.sha256').read_text().strip(),'Frozen plan changed')
    plan=json.loads(planpath.read_text())
    mpath=module.checked_path(manifest_path,checked)
    manifest=json.loads(mpath.read_text());records=manifest['records']
    module.require(isinstance(records,list) and len(records)>=12,'Need all12 participant/source/repeat records')
    grouped={}
    for r in records:
        sid,source,rep=r['subject'],r['source'],int(r['repeat'])
        module.require(sid in module.CASES and source in ('PP','PT') and rep in (1,2),'Invalid run labels')
        module.require(r.get('session',module.CASES[sid])==module.CASES[sid],'Session mismatch')
        key=r.get('phase','anatomical_qc'),sid
        module.require((rep,source) not in grouped.setdefault(key,{}),'Duplicate manifest run')
        grouped[key][rep,source]=r
    phases=sorted({p for p,_ in grouped})
    module.require(all((p,s) in grouped for p in phases for s in module.CASES),'Manifest missing participant/phase')
    anatomy_cache={};result=[]
    for (phase,sid),group in sorted(grouped.items()):
        module.require(set(group)==set(ORDER),'Incomplete four-run group')
        if sid not in anatomy_cache:anatomy_cache[sid]=module.anatomy(sid,checked,plan)
        vertices,footprints,pp,pt,dorsal,ventral=anatomy_cache[sid]
        pools={};states=[]
        for (rep,source),rec in sorted(group.items()):
            path,original_path,qc=module.verify_run_ancestry(rec,phase,sid,source,rep,checked,digest)
            with np.load(path,allow_pickle=False) as z:pairs={k:z[k] for k in z.files}
            with np.load(original_path,allow_pickle=False) as z:original={k:z[k] for k in z.files}
            module.require(set(pairs)==set(original),'Pair schema changed')
            lookup={int(parent):i for i,parent in enumerate(original['streamline_id'])}
            module.require(all(int(i) in lookup for i in pairs['streamline_id']),'Foreign parent ID')
            indices=np.asarray([lookup[int(i)] for i in pairs['streamline_id']],dtype=int)
            module.require(all(np.array_equal(v,original[k][indices]) for k,v in pairs.items()),'Pair changed from original same-run mapping')
            module.validate_pairings(pairs,2.,len(vertices),pp,pt,dorsal|ventral)
            module.require(np.all(pairs['source_code']=={'PP':1,'PT':2}[source]),'Source mismatch')
            module.require(np.array_equal(pairs['target_code'],np.where(dorsal[pairs['target_vertex']],3,4)),'Target mismatch')
            if rec.get('accepted_ids'):
                ids=np.load(module.checked_path(rec['accepted_ids'],checked),allow_pickle=False)
                module.require(ids.ndim==1 and np.issubdtype(ids.dtype,np.integer) and len(np.unique(ids))==len(ids),'Invalid retained IDs')
                module.require(np.isin(ids,pairs['streamline_id']).all(),'Retained IDs outside own run')
                keep=np.isin(pairs['streamline_id'],ids);pairs={k:v[keep] for k,v in pairs.items()}
            order=np.argsort(pairs['streamline_id'],kind='stable');pools[rep,source]={k:v[order] for k,v in pairs.items()}
            states.append({'source':source,'repeat':rep,'status':qc['status'],'pending_union':qc['pending_union'],
                           'sensitivity_empty_input_no_filtering_performed':qc.get('sensitivity_empty_input_no_filtering_performed',False)})
        result.append({'subject':sid,'session':module.CASES[sid],'phase':phase,'pools':pools,'footprints':footprints,'qc_states':states})
    return result

def values_at_level(pools, masks, rows, fp):
    values={}
    for rep in (1,2):
        metrics=fp.metrics(masks[rep,'PP'],masks[rep,'PT'])
        backend.require(all(v['status']=='estimable' for v in metrics.values()),'Unexpected empty supported footprint')
        values.update({f'repeat{rep}_{k}':v['value'] for k,v in metrics.items()})
        for source in ('PP','PT'):
            frac=float(np.mean(pools[rep,source]['target_code'][rows[rep,source]]==3))
            values[f'repeat{rep}_{source}_MFG_endpoint_fraction']=frac
    c='PT_minus_PP_dorsal_ventral_contrast'
    v1,v2=values['repeat1_'+c],values['repeat2_'+c]
    values['repeat2_minus_repeat1_contrast']=v2-v1
    values['absolute_contrast_difference']=abs(v2-v1)
    values['contrast_sign_agreement']=float(np.sign(v1)==np.sign(v2))
    for source in ('PP','PT'):
        values[source+'_across_repeat_Jaccard']=backend.jaccard(fp,masks[1,source],masks[2,source])
        values[source+'_absolute_MFG_endpoint_fraction_difference']=abs(values[f'repeat2_{source}_MFG_endpoint_fraction']-values[f'repeat1_{source}_MFG_endpoint_fraction'])
        for label,region in [('MFG',fp.dorsal),('IFG',fp.ventral)]:
            delta=backend.mask_coverage(fp,masks[2,source],region)-backend.mask_coverage(fp,masks[1,source],region)
            values[f'{source}_{label}_repeat2_minus_repeat1_coverage']=delta
            values[f'{source}_{label}_absolute_coverage_difference']=abs(delta)
    return values

def nested_compare(pools, fp, requested=LADDER, include_full=True):
    """Use a fresh random permutation per draw/pool, shared across all levels."""
    counts={f'repeat{r}_{s}':len(pools[r,s]['streamline_id']) for r,s in ORDER}
    maximum=min(counts.values())
    levels=sorted(set(requested)|({maximum} if include_full else set()))
    supported=[m for m in levels if FLOOR<=m<=maximum]
    rows=[];saved={key:[] for key in ORDER};by_level={m:[] for m in supported}
    rng=np.random.default_rng(SEED)
    max_level=max(supported,default=0)
    for draw in range(DRAWS if supported else 0):
        permutations={key:rng.permutation(len(pools[key]['streamline_id']))[:max_level] for key in ORDER}
        for key in ORDER:saved[key].append(pools[key]['streamline_id'][permutations[key]])
        masks={key:np.zeros(len(fp.areas),dtype=bool) for key in ORDER}
        previous=0
        for m in supported:
            selections={key:permutations[key][:m] for key in ORDER}
            for key in ORDER:
                additional=permutations[key][previous:m]
                masks[key] |= fp.footprint(pools[key]['target_vertex'][additional],2.)
            vals=values_at_level(pools,masks,selections,fp)
            row={'draw':draw,'matched_paths_per_run':m,**vals}
            rows.append(row);by_level[m].append({'draw':draw,**vals});previous=m
    results=[]
    for m in levels:
        available=m in supported
        result={'matched_paths_per_run':m,'prespecified_ladder_level':m in requested,
                'full_four_pool_minimum':include_full and m==maximum,'status':'estimable' if available else 'non_estimable',
                'draws_performed':DRAWS if available else 0,'metrics':backend.summarize_rows(by_level[m]) if available else None}
        if not available:result['reason']='below20_support_floor' if m<FLOOR else 'one_or_more_run_pools_smaller_than_this_level'
        results.append(result)
    stored={key:np.asarray(v,dtype=np.int64).reshape(DRAWS if supported else 0,max_level) for key,v in saved.items()}
    return {'pool_counts':counts,'four_pool_minimum':maximum,'levels':results},rows,stored

def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['subject','phase','status']);w.writeheader();w.writerows(rows)

def same_source_nested(pools,fp,source):
    """Secondary: only this source's two repeats are matched, no PP/PT contrast."""
    keys=((1,source),(2,source));counts={f'repeat{r}':len(pools[r,source]['streamline_id']) for r in (1,2)}
    maximum=min(counts.values());levels=sorted(set(LADDER)|{maximum})
    supported=[m for m in levels if FLOOR<=m<=maximum];max_level=max(supported,default=0)
    rng=np.random.default_rng(SEED);rows=[];by_level={m:[] for m in supported};saved={key:[] for key in keys}
    for draw in range(DRAWS if supported else 0):
        permutations={key:rng.permutation(len(pools[key]['streamline_id']))[:max_level] for key in keys}
        for key in keys:saved[key].append(pools[key]['streamline_id'][permutations[key]])
        masks={key:np.zeros(len(fp.areas),dtype=bool) for key in keys};previous=0
        for m in supported:
            values={}
            for key in keys:
                rep,_=key;additional=permutations[key][previous:m]
                masks[key] |= fp.footprint(pools[key]['target_vertex'][additional],2.)
                values[f'repeat{rep}_MFG_endpoint_fraction']=float(np.mean(pools[key]['target_code'][permutations[key][:m]]==3))
                for region,mask in [('MFG',fp.dorsal),('IFG',fp.ventral)]:values[f'repeat{rep}_{region}_coverage']=backend.mask_coverage(fp,masks[key],mask)
            values['across_repeat_Jaccard']=backend.jaccard(fp,masks[1,source],masks[2,source])
            values['absolute_MFG_endpoint_fraction_difference']=abs(values['repeat2_MFG_endpoint_fraction']-values['repeat1_MFG_endpoint_fraction'])
            for region in ('MFG','IFG'):values[f'{region}_absolute_coverage_difference']=abs(values[f'repeat2_{region}_coverage']-values[f'repeat1_{region}_coverage'])
            rows.append({'draw':draw,'matched_paths_per_run':m,**values});by_level[m].append({'draw':draw,**values});previous=m
    result=[]
    for m in levels:
        available=m in supported
        entry={'matched_paths_per_run':m,'prespecified_ladder_level':m in LADDER,'full_two_pool_minimum':m==maximum,
               'status':'estimable' if available else 'non_estimable','draws_performed':DRAWS if available else 0,
               'metrics':backend.summarize_rows(by_level[m]) if available else None}
        if not available:entry['reason']='below20_support_floor' if m<FLOOR else 'one_or_both_same_source_run_pools_smaller_than_level'
        result.append(entry)
    stored={key:np.asarray(v,dtype=np.int64).reshape(DRAWS if supported else 0,max_level) for key,v in saved.items()}
    return {'source':source,'pool_counts':counts,'two_pool_minimum':maximum,'levels':result},rows,stored

def run(manifest_path, output, compare_pilot=False):
    output=Path(output).resolve();backend.require(not output.exists(),'Preserve existing convergence results')
    frozen=json.loads((B/'config/protocol.frozen.json').read_text())
    planned=frozen['comparison']['convergence']
    backend.require(planned['matched_path_counts']==list(LADDER) and planned['draws']==DRAWS
                    and planned['random_seed']==SEED and planned['include_full_four_pool_minimum'] is True,
                    'Implementation differs from frozen convergence parameters')
    backend.require(frozen['comparison']['minimum_matched_paths']==FLOOR and frozen['comparison']['native_white_footprint_mm']==2,
                    'Unexpected support floor or footprint definition')
    checked={str(Path(__file__).resolve()):backend.sha256(__file__),str(Path(backend.__file__).resolve()):backend.sha256(backend.__file__)}
    addendum_path=B/'config/convergence_source_only_addendum.json'
    backend.checked_path({'path':str(addendum_path),'sha256':SOURCE_ONLY_ADDENDUM_SHA},checked)
    addendum=json.loads(addendum_path.read_text())
    backend.require(addendum['parent_protocol_sha256']==backend.sha256(B/'config/protocol.frozen.json')
                    and addendum['counts']==list(LADDER) and addendum['draws']==DRAWS
                    and addendum['random_seed']==SEED and addendum['include_minimum_two_source_pools'] is True,
                    'Secondary source-only addendum differs from implementation')
    groups=load_groups(backend,manifest_path,checked)
    cases=[];draws=[];saved={};source_cases=[];source_draws=[];source_ids={}
    for group in groups:
        result,rows,ids=nested_compare(group['pools'],group['footprints'])
        sid,phase=group['subject'],group['phase']
        cases.append({'subject':sid,'session':group['session'],'phase':phase,'condition':'250000_attempts',
                      'qc_run_states':group['qc_states'],'pending_anatomical_review':any(s['pending_union']>0 for s in group['qc_states']),**result})
        draws.extend({'subject':sid,'phase':phase,'condition':'250000_attempts',**r} for r in rows)
        for (rep,source),a in ids.items():saved[f'{phase}__{sid}__{source}__repeat{rep}']=a
        for source in ('PP','PT'):
            secondary,srows,sids=same_source_nested(group['pools'],group['footprints'],source)
            source_cases.append({'subject':sid,'session':group['session'],'phase':phase,'condition':'250000_attempts',
                                 'pending_anatomical_review':any(s['pending_union']>0 for s in group['qc_states']),**secondary})
            source_draws.extend({'subject':sid,'phase':phase,'condition':'250000_attempts','source':source,**row} for row in srows)
            for (rep,_),a in sids.items():source_ids[f'{phase}__{sid}__{source}__repeat{rep}']=a
        print(sid,phase,'convergence levels',[r['matched_paths_per_run'] for r in result['levels'] if r['status']=='estimable'],flush=True)
    pilot_cases=[];pilot_draws=[];pilot_ids={}
    if compare_pilot:
        backend.require(any(g['phase']=='anatomical_qc' for g in groups),'Pilot comparison requires expanded primary anatomical-QC groups')
        old_script=PILOT/'scripts/compare_repeats.py'
        spec=importlib.util.spec_from_file_location('separate_pilot_backend',old_script);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        checked[str(old_script)]=backend.sha256(old_script)
        older=load_groups(old,PILOT/'config/primary_comparison_manifest.json',checked)
        # Pilot minimum was29 inS029; other participants were under20. Fixed before new outcomes.
        for sid in backend.CASES:
            first=next(g for g in older if g['subject']==sid and g['phase']=='anatomical_qc')
            later=next((g for g in groups if g['subject']==sid and g['phase']=='anatomical_qc'),None)
            if later is None:continue
            minimum_old=min(len(p['streamline_id']) for p in first['pools'].values())
            if sid!='7T_s029':
                backend.require(minimum_old<FLOOR,'Pilot support changed unexpectedly')
                pilot_cases.append({'subject':sid,'status':'non_estimable','reason':'pilot_below20_in_a_four_pool_component','pilot_four_pool_minimum':minimum_old})
                continue
            backend.require(minimum_old==29,'Frozen pilot matched support changed')
            for condition,g in [('10000_attempts_pilot',first),('250000_attempts',later)]:
                result,rows,ids=nested_compare(g['pools'],g['footprints'],requested=(29,),include_full=False)
                pilot_cases.append({'subject':sid,'condition':condition,'phase':'anatomical_qc','matched_comparison_count':29,**result})
                pilot_draws.extend({'subject':sid,'phase':'anatomical_qc','condition':condition,**r} for r in rows)
                for (rep,source),a in ids.items():pilot_ids[f'{condition}__{sid}__{source}__repeat{rep}']=a
    backend.require(all(backend.sha256(p)==h for p,h in checked.items()),'Input changed during convergence analysis')
    output.mkdir(parents=True)
    write_csv(output/'convergence_draws.csv',draws)
    np.savez_compressed(output/'nested_run_local_parent_ids.npz',**saved)
    write_csv(output/'source_only_convergence_draws.csv',source_draws)
    np.savez_compressed(output/'source_only_nested_parent_ids.npz',**source_ids)
    source_summary={'status':'COMPLETE_SECONDARY_SAME_SOURCE_COUNT_CONVERGENCE','created_utc':datetime.now(timezone.utc).isoformat(),
                    'script_sha256':backend.sha256(__file__),'addendum_path':str(addendum_path),'addendum_sha256':SOURCE_ONLY_ADDENDUM_SHA,
                    'input_sha256':checked,'cases':source_cases,'prespecified_counts':list(LADDER),'draws':DRAWS,'random_seed':SEED,
                    'interpretation':'Each source matched only between its own repeats. Different PP/PT counts do not support a paired PP/PT comparison. Accepted-path subsampling, not nestedseed budgets. Subsampling ranges are not populationCIs; no anatomicaltruth claim.',
                    'output_sha256':{str(output/name):backend.sha256(output/name) for name in ('source_only_convergence_draws.csv','source_only_nested_parent_ids.npz')}}
    backend.write_json(output/'source_only_convergence_summary.json',source_summary)
    if compare_pilot:
        write_csv(output/'pilot_fixed29_draws.csv',pilot_draws)
        np.savez_compressed(output/'pilot_fixed29_parent_ids.npz',**pilot_ids)
    summary={'status':'COMPLETE_NESTED_ACCEPTED_PATH_CONVERGENCE','created_utc':datetime.now(timezone.utc).isoformat(),
             'script_sha256':backend.sha256(__file__),'input_sha256':checked,'cases':cases,'pilot_fixed29_comparison':pilot_cases,
             'prespecified_counts':list(LADDER),'full_minimum_also_evaluated':True,'draws':DRAWS,'random_seed':SEED,
             'secondary_same_source_summary':str(output/'source_only_convergence_summary.json'),
             'sampling':'For each draw, independent random permutation of each of PP1/PT1/PP2/PT2. Every largerlevel uses a prefix extension of the same permutation, with no replacement. Differentdraws may overlap.',
             'counts_are':'QC-retained accepted pathways per run, NOT attempted seeds or new participants.',
             'primary_measurement':'Native white2mm geodesic footprint area coverage and original PP/PT regional contrast; exact endpointassignments unchanged.',
             'additional_descriptive_measurement':'MFG endpoint fractions and differences between repeats. These do not replace surfacecoverage primary.',
             'interpretation':'IncreasingJaccard can partlyreflect more surface being covered. Stable spatial sampling is not anatomicalvalidation. Subsamplingpercentiles are not populationconfidenceintervals. No data-driven convergence cutoff.',
             'pilot_scope':'Old and new condition compared at29acceptedpaths onlyinS029; pools kept separate; not the same attempted budget. This assesses whether differences persist after matching accepted-path support.',
             'output_sha256':{str(p):backend.sha256(p) for p in output.iterdir() if p.is_file()}}
    backend.write_json(output/'convergence_summary.json',summary)
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True,type=Path);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--compare-pilot',action='store_true')
    args=ap.parse_args();run(args.manifest,args.output,args.compare_pilot)
