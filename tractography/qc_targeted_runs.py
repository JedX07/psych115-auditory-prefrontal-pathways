"""Apply existing geometric and tissue QC to new full parents without overwriting."""
from pathlib import Path
import argparse, csv, hashlib, json, sys, warnings, inspect
from datetime import datetime, timezone
sys.dont_write_bytecode=True
import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from dipy.tracking.metrics import winding
B=Path(__file__).resolve().parents[1]; R=B.parent
sys.path.insert(0,str(R/'scripts'))
from run_s003_pathway_pilot import read_tck_endpoints, write_selected_tck

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()
def write(p,obj):
    Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def inspect_track(track,ref,mask,tissues,inv_surface):
    assert np.isfinite(track).all() and len(track)>=2
    d=np.linalg.norm(np.diff(track.astype(float),axis=0),axis=1)
    assert np.all(d>0), 'Duplicate consecutive point'
    arc=np.r_[0.,np.cumsum(d)]
    s=np.linspace(0,arc[-1],max(2,int(np.ceil(arc[-1]/.45))+1))
    xyz=np.column_stack([np.interp(s,arc,track[:,k]) for k in range(3)])
    vox=nib.affines.apply_affine(np.linalg.inv(ref.affine),xyz)
    assert np.all((vox>=0)&(vox<=np.array(ref.shape[:3])-1)), 'Route outside FOV'
    outside=map_coordinates(mask,vox.T,order=0,mode='constant',cval=0)<=0
    interior=(s>=3)&(s<=arc[-1]-3)
    assert interior.any(), 'No interior samples'
    csf=map_coordinates(tissues[...,3],vox.T,order=1,mode='constant',cval=0)
    with warnings.catch_warnings(record=True): w=float(winding(track))
    x=float(nib.affines.apply_affine(inv_surface,track)[:,0].min())
    assert np.isfinite(w) and np.isfinite(x), 'Undefined geometry'
    flags=[]
    if x< -5: flags.append('contralateral_candidate_requires_T1_review')
    if outside.any(): flags.append('outside_existing_brainmask_requires_review')
    if np.any(csf[interior]>.5): flags.append('high_CSF_interior_requires_review')
    return {'length_mm':float(arc[-1]),'projected_winding_deg':w,'minimum_native_tkr_x_mm':x,
            'outside_mask_sample_count':int(outside.sum()),'interior_max_CSF':float(csf[interior].max()),
            'review_flags':flags,'winding_excluded':w>=360}

def run(run_dir,subject,source,repeat,review_file=None):
    run_dir=Path(run_dir).resolve(); out=run_dir/'qc'
    assert not out.exists(), 'Preserve previous QC outputs'
    ppath=B/'config/protocol.frozen.json'; plan=json.loads(ppath.read_text())
    assert sha(ppath)==(B/'config/protocol.sha256').read_text().strip()
    assert run_dir==B/'runs'/subject/source/f'repeat{repeat}', 'Run-directory identity mismatch'
    run_record=json.loads((run_dir/'run.json').read_text())
    spec=run_record['spec']
    assert (spec['subject'],spec['source_roi'],spec['repeat'])==(subject,source,repeat)
    assert run_record['protocol_sha256']==sha(ppath)
    complete=json.loads((run_dir/'completion.json').read_text())
    assert sha(run_dir/'tracks.tck')==complete['validation']['outputs']['tracks.tck']['sha256']
    oldqcpath=Path(plan['qc']['reference_protocol'])
    assert sha(oldqcpath)==plan['qc']['reference_sha256']
    oldqc=json.loads(oldqcpath.read_text())
    assert sha(inspect.getsourcefile(winding))==oldqc['winding_implementation_sha256']
    inv=json.loads((R/'scilpy_2026-11-27/provenance/active_three_tracking_input_inventory.json').read_text())
    case=next(c for c in inv['cases'] if c['subject']==subject)
    assert {'subject':subject,'session':case['session']} in plan['cases']
    oldpath=R/f'results/{subject[3:]}_pathway_pilot_2026-11-27/frozen_protocol.json'
    assert sha(oldpath)==plan['preserved_original_files'][str(oldpath)]
    for key in ('reference','mask','five_tt'):
        record=case['local_inputs'][key]
        assert sha(record['path'])==record['sha256']==plan['preserved_original_files'][record['path']]
    old=json.loads(oldpath.read_text())
    ref=nib.load(case['local_inputs']['reference']['path'])
    mask=nib.load(case['local_inputs']['mask']['path']); tissues=nib.load(case['local_inputs']['five_tt']['path'])
    for im in (mask,tissues): assert im.shape[:3]==ref.shape[:3] and np.allclose(im.affine,ref.affine,atol=1e-4,rtol=0)
    mask=mask.get_fdata(dtype=np.float32); tissues=tissues.get_fdata(dtype=np.float32)
    invsurface=np.linalg.inv(np.asarray(old['source_surface_to_DWI_world']))
    ep,starts,stops,data,info=read_tck_endpoints(run_dir/'tracks.tck')
    pairs={}
    for cap in (1,2,3):
        with np.load(run_dir/f'endpoint_analysis/pairs_capture_{cap}mm.npz') as z: pairs[cap]={k:z[k] for k in z.files}
    ids=sorted(set().union(*(set(p['streamline_id'].tolist()) for p in pairs.values())))
    reviews={}
    if review_file:
        rev=json.loads(Path(review_file).read_text())
        reviews={int(x['parent_id']):x for x in rev['records'] if (x['subject'],x['source'],x['repeat'])==(subject,source,repeat)}
    out.mkdir(); rows=[]; accepted=[]; pending=[]; excluded=[]
    trackhashes=set()
    for parent in ids:
        track=np.array(data[starts[parent]:stops[parent]])
        digest=hashlib.sha256(track.tobytes()).hexdigest()
        assert digest not in trackhashes, 'Duplicate full streamline'
        trackhashes.add(digest)
        for cap,p in pairs.items():
            at=np.flatnonzero(p['streamline_id']==parent)
            if not len(at): continue
            assert len(at)==1
            i=at[0]; e=int(p['source_end_index'][i])
            assert int(p['source_code'][i])=={'PP':1,'PT':2}[source]
            assert np.array_equal(ep[parent,e],p['source_endpoint_RAS_mm'][i])
            assert np.array_equal(ep[parent,1-e],p['target_endpoint_RAS_mm'][i])
        result=inspect_track(track,ref,mask,tissues,invsurface)
        review=reviews.get(parent)
        flags=result['review_flags']; unresolved=bool(flags) and review is None
        if review is not None:
            assert review['track_coordinate_sha256']==digest
            assert review['decision'] in ('retain','exclude') and review['evidence']
        if result['winding_excluded'] or (review and review['decision']=='exclude'):
            status='excluded'; excluded.append(parent)
        elif unresolved:
            status='pending_review'; pending.append(parent)
        else:
            status='retained'; accepted.append(parent)
        rows.append({'subject':subject,'session':case['session'],'source':source,'repeat':repeat,
             'run_local_parent_id':parent,'primary_r2':parent in pairs[2]['streamline_id'],
             **{k:v for k,v in result.items() if k!='review_flags'},'review_flags':';'.join(flags),
             'review_completed':review is not None,'status':status,'track_coordinate_sha256':digest})
    fieldnames=list(rows[0]) if rows else ['subject','session','source','repeat','run_local_parent_id','status']
    with (out/'decisions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fieldnames); w.writeheader(); w.writerows(rows)
    caps={}
    for cap,p in pairs.items():
        keep=np.isin(p['streamline_id'],accepted)
        np.savez_compressed(out/f'pairs_capture_{cap}mm.npz',**{k:v[keep] for k,v in p.items()})
        kept=p['streamline_id'][keep].astype(np.int64)
        np.save(out/f'accepted_ids_capture_{cap}mm.npy',kept)
        pend=p['streamline_id'][np.isin(p['streamline_id'],pending)].astype(np.int64)
        np.save(out/f'pending_ids_capture_{cap}mm.npy',pend)
        caps[str(cap)]={'input':len(keep),'retained':int(keep.sum()),'pending':len(pend),'excluded':int(np.isin(p['streamline_id'],excluded).sum())}
    for label,selected in [('retained',accepted),('excluded',excluded),('pending',pending)]:
        primary=sorted(set(selected)&set(pairs[2]['streamline_id']))
        export=out/f'{label}_full_parents.tck'
        write_selected_tck(export,data,starts,stops,primary)
        saved=nib.streamlines.load(export).streamlines
        assert len(saved)==len(primary)
        assert all(np.array_equal(t,data[starts[parent]:stops[parent]]) for t,parent in zip(saved,primary)), 'Full-parent export changed coordinates'
        np.save(out/f'{label}_ids.npy',np.array(primary,dtype=np.int64))
    inputs=[run_dir/'tracks.tck',run_dir/'run.json',run_dir/'completion.json',ppath,oldpath,oldqcpath,
            *[Path(case['local_inputs'][k]['path']) for k in ('reference','mask','five_tt')],
            *[run_dir/f'endpoint_analysis/pairs_capture_{c}mm.npz' for c in (1,2,3)]]
    summary={'status':'PENDING_ANATOMICAL_REVIEW' if pending else 'COMPLETE_ANATOMICAL_GEOMETRIC_QC',
       'subject':subject,'session':case['session'],'source':source,'repeat':repeat,
       'created_utc':datetime.now(timezone.utc).isoformat(),'script_sha256':sha(__file__),
       'input_sha256':{str(p):sha(p) for p in inputs},'captures':caps,
       'union_count':len(ids),'retained_union':len(accepted),'excluded_union':len(excluded),'pending_union':len(pending),
       'other_flags_already_winding_excluded':[r['run_local_parent_id'] for r in rows if r['winding_excluded'] and r['review_flags']],
       'retention_is_anatomical_truth':False,'originals_modified':False,
       'output_sha256':{str(p):sha(p) for p in out.iterdir() if p.is_file()}}
    write(out/'summary.json',summary)
    print(subject,source,repeat,summary['status'],caps,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--run-directory',required=True); ap.add_argument('--subject',required=True)
    ap.add_argument('--source',choices=['PP','PT'],required=True); ap.add_argument('--repeat',type=int,required=True); ap.add_argument('--review-file')
    a=ap.parse_args();run(a.run_directory,a.subject,a.source,a.repeat,a.review_file)
