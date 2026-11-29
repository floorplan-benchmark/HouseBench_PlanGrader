"""Single-case and batch ground-truth fidelity (D1) CLI on unified inputs; model-agnostic."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from preprocessing.storage import read,write_once
from preprocessing.geometry_rules import require
from preprocessing.frozen import digest
from .evaluator import evaluate,PROTOCOL_VERSION
from .profile import profile


def batch_failure(output,entry,loaded,exc,config):
    """Emit an isolated error result when loading or manifest identity validation fails; unsubstantiated scores remain null."""
    p,pid=profile(config)
    result=dict(dimension_key='gt_fidelity',display_index=1,protocol_version=PROTOCOL_VERSION,
                case_id=entry.get('case_id'),batch_item_id=entry['id'],
                status='evaluation_error',reason=str(exc),error_type=type(exc).__name__,
                error_stage='batch_input_or_execution',metrics={},score_0_1=None,score_0_5=None,
                profile_id=p['profile_id'],profile_sha256=pid,input_sha256={})
    for key in ('model_id','trial_id'):
        if key in entry:result[key]=entry[key]
    for key,value in loaded.items():
        try:result['input_sha256'][key]=digest(value)
        except (ValueError,TypeError,OverflowError):pass
    ref=loaded.get('reference')
    if isinstance(ref,dict) and isinstance(ref.get('reference_id'),str):result['reference_id']=ref['reference_id']
    gen=loaded.get('generated')
    if result['case_id'] is None and isinstance(gen,dict) and isinstance(gen.get('case_id'),str):result['case_id']=gen['case_id']
    result['result_id']=digest(result)
    write_once(output/'profile.json',p)
    write_once(output/'d1_result.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    score=sub.add_parser('score');score.add_argument('--generated',type=Path,required=True);score.add_argument('--reference',type=Path)
    batch=sub.add_parser('batch',help='Evaluate each floor plan in the manifest independently without cross-case or model-level aggregation');batch.add_argument('--manifest',type=Path,required=True)
    for item in [score,batch]:item.add_argument('--output',type=Path,required=True);item.add_argument('--profile',type=Path)
    args=parser.parse_args();config=read(args.profile) if getattr(args,'profile',None) else None
    require(not args.output.resolve().is_relative_to(Path(__file__).resolve().parent),'Output path must not be inside the D1_gt_fidelity code directory')
    profile(config)  # Validate the global profile configuration before writing any case outputs.
    if args.command=='score':
        result=evaluate(read(args.generated),read(args.reference) if args.reference else None,args.output,config)
        if result['status'] not in {'complete','not_applicable'}:raise SystemExit(2)
    else:
        data=read(args.manifest);require(isinstance(data,dict) and data.get('schema')=='gt_fidelity_manifest/1.0'
            and isinstance(data.get('cases'),list),'Manifest must use schema gt_fidelity_manifest/1.0 with a cases list')
        require(not args.output.exists() or not any(args.output.iterdir()),'Batch output directory must be new or empty')
        require(not data.get('baseline_set'),'Baseline calibration is not supported in D1 batch mode; batch evaluation only outputs per-case raw scores across the four metrics (with two IoU sub-metrics)')
        rows=[];seen=set()
        manifest_root=args.manifest.resolve().parent
        def safe_manifest_path(rel):
            require(isinstance(rel,str) and rel.strip() and not Path(rel).is_absolute() and '..' not in Path(rel).parts,'Manifest input path must be a safe relative path')
            resolved=(manifest_root/rel).resolve()
            require(resolved.is_relative_to(manifest_root),'Manifest input path escapes manifest directory')
            return resolved
        # Validate only the execution manifest and output paths; do not infer expected trial counts or restrict model/case coverage.
        for entry in data['cases']:
            require(isinstance(entry,dict),'Each manifest case entry must be a JSON object')
            eid=entry.get('id');require(isinstance(eid,str) and eid and eid not in seen and eid not in {'.','..'} and not any(c in eid for c in '/\\:'),'Invalid or duplicate case entry id');seen.add(eid)
            for field in ['generated','reference']:
                if isinstance(entry.get(field),str) and entry[field].strip():
                    path=safe_manifest_path(entry[field])
                    require(not path.is_relative_to(args.output.resolve()),'Output directory must not contain any input files being evaluated')
        for entry in data['cases']:
            eid=entry['id']
            identity={k:entry[k] for k in ['model_id','case_id','trial_id'] if k in entry}
            loaded={}
            try:
                ref=read(safe_manifest_path(entry['reference'])) if entry.get('reference') else None
                loaded['reference']=ref
                require(isinstance(entry.get('generated'),str) and entry['generated'].strip(),'Missing generated path; generation failure logs cannot substitute for floor plan input')
                gen=read(safe_manifest_path(entry['generated']));loaded['generated']=gen
                if 'case_id' in entry:require(gen.get('case_id')==entry['case_id'],'Generated file case_id does not match the manifest entry case_id')
                result=evaluate(gen,ref,args.output/eid,config)
                identity['case_id']=result['case_id']
                rows.append(dict(id=eid,**identity,status=result['status'],score_0_1=result['score_0_1'],score_0_5=result['score_0_5'],reason=result.get('reason'),
                    reference_id=result.get('reference_id'),reference_sha256=result.get('input_sha256',{}).get('reference'),
                    generated_sha256=result.get('input_sha256',{}).get('generated'),profile_sha256=result.get('profile_sha256')))
            except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
                result=batch_failure(args.output/eid,entry,loaded,exc,config)
                rows.append(dict(id=eid,**identity,status=result['status'],reason=result['reason'],
                    score_0_1=None,score_0_5=None,reference_id=result.get('reference_id'),
                    reference_sha256=result['input_sha256'].get('reference'),
                    generated_sha256=result['input_sha256'].get('generated'),profile_sha256=result['profile_sha256']))
        summary=dict(schema='gt_fidelity_batch_result/1.0',evaluation_scope='independent_layouts',dimension_key='gt_fidelity',display_index=1,cases=rows)
        write_once(args.output/'summary.json',summary)
        if any(r['status'] not in {'complete','not_applicable'} for r in rows):raise SystemExit(2)


if __name__=='__main__':main()
