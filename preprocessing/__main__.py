"""Unified preprocessing entry point: reuses supplied frozen matching by default; new versions require an explicit flag, and batches are immutable."""
import argparse
from pathlib import Path
import sys
import json

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from preprocessing.matching import preprocess, OBJECTIVE_VERSION
from preprocessing.features import RoomContext
from preprocessing.frozen import digest, validate_frozen, input_digests
from preprocessing.geometry_rules import require, GEOMETRY_VERSION
from preprocessing.storage import read, write_once, transaction, file_digest

AUXILIARY_PATHS = ('spatial_context', 'validity_config')


def run_case(req_path,gen_path,area_path,output,*,case_id=None,time_limit_s=60.0,matching_path=None,new_matching_version=False,context_paths=None):
    req,gen=read(req_path),read(gen_path);area=read(area_path) if area_path else None
    require(isinstance(req,dict) and isinstance(gen,dict),'Top-level requirements and generated payloads must be JSON objects')
    if case_id is not None:require(req.get('case_id')==case_id and gen.get('case_id')==case_id,'Manifest case_id does not match input files')
    supplied=read(matching_path) if matching_path else None
    context_paths={} if context_paths is None else context_paths
    require(isinstance(context_paths,dict) and set(context_paths)<=set(AUXILIARY_PATHS),'Unsupported auxiliary context path key')
    contexts={key:read(path) for key,path in context_paths.items() if path is not None}
    spatial_ctx = contexts.get('spatial_context')
    val_cfg = contexts.get('validity_config')
    identity=dict(inputs=input_digests(req,gen,area,spatial_context=spatial_ctx,validity_config=val_cfg),
                  supplied=supplied,new_matching_version=new_matching_version,
                  time_limit_s=time_limit_s,objective_version=OBJECTIVE_VERSION,geometry_version=GEOMETRY_VERSION)
    if contexts:identity['auxiliary_contexts']=contexts
    fingerprint=digest(identity)
    def populate(stage):
        if matching_path and not new_matching_version:
            ctx = RoomContext(req,gen,area,spatial_context=spatial_ctx,validity_config=val_cfg)
            bind_ctx = 'O5' in ctx.enabled
            validate_frozen(
                supplied,req,gen,area,ctx,
                spatial_context=spatial_ctx if bind_ctx else None,
                validity_config=val_cfg if bind_ctx else None,
                check_context_digests=bind_ctx,
            )
            artifact=supplied
        else:
            artifact=preprocess(req,gen,area,time_limit_s=time_limit_s,spatial_context=spatial_ctx,validity_config=val_cfg)
        write_once(stage/'requirements.json',req);write_once(stage/'generated.json',gen)
        if area_path:write_once(stage/'area_ranges.json',area)
        for key,value in contexts.items():write_once(stage/(key+'.json'),value)
        name='matching.json' if artifact.get('frozen') else 'matching_failure.json'
        write_once(stage/name,artifact)
        return 0 if artifact.get('frozen') else 2
    code=transaction(output,fingerprint,populate)
    artifact=read(output/('matching.json' if code==0 else 'matching_failure.json'))
    if code==0:
        ctx = RoomContext(req,gen,area,spatial_context=spatial_ctx,validity_config=val_cfg)
        bind_ctx = 'O5' in ctx.enabled
        validate_frozen(
            artifact,req,gen,area,ctx,
            spatial_context=spatial_ctx if bind_ctx else None,
            validity_config=val_cfg if bind_ctx else None,
            check_context_digests=bind_ctx,
        )
    return artifact


def batch(manifest_path,output,time_limit_s=60.0,*,new_matching_version=False):
    manifest_path=manifest_path.resolve();output=output.resolve();data=read(manifest_path)
    require(isinstance(data,dict) and data.get('schema')=='evaluation_batch/1.0'
            and isinstance(data.get('items'),list) and data['items'],'Non-empty unified batch manifest is required')
    seen=set();normalized=[];protected={manifest_path};sources={}
    for item in data['items']:
        require(isinstance(item,dict),'Each batch item must be a JSON object')
        case=item.get('case_id')
        require(isinstance(case,str) and case and case not in {'.','..'} and not any(c in case for c in '/\\:'),'Invalid case_id')
        output_id=item.get('id',case)
        require(isinstance(output_id,str) and output_id and output_id not in {'.','..'} and not any(c in output_id for c in '/\\:'),'Invalid batch item id')
        require(output_id not in seen,'Duplicate batch output id; distinct generated layouts for the same case_id must use unique ids');seen.add(output_id)
        row=dict(case_id=case)
        for key in ('id','model_id','trial_id'):
            if key in item:
                require(isinstance(item[key],str) and item[key].strip(),f'{key} must be a non-empty string')
                row[key]=item[key]
        if 'input_error' in item:
            row['input_error']=str(item['input_error']);normalized.append(row);continue
        manifest_root=manifest_path.parent
        for key in ['requirements','generated','area_ranges','matching',*AUXILIARY_PATHS]:
            value=item.get(key)
            if key in {'area_ranges','matching',*AUXILIARY_PATHS} and value is None:continue
            if not isinstance(value,str) or not value.strip():
                row['input_error']=f'{key} must be a non-empty path string';continue
            rel_p=Path(value)
            if rel_p.is_absolute() or '..' in rel_p.parts:
                row['input_error']=f'{key} must be a safe relative path';continue
            path=(manifest_root/rel_p).resolve()
            if not path.is_relative_to(manifest_root):
                row['input_error']=f'{key} escapes manifest directory';continue
            row[key]=path;protected.add(path)
            rel_key=path.relative_to(manifest_root).as_posix()
            try:sources[rel_key]=file_digest(path)
            except OSError as exc:sources[rel_key]={'error':type(exc).__name__}
        normalized.append(row)
    destinations={output/'manifest.json',output/'summary.json',output/'state.json'}
    for output_id in seen:
        destinations.update(output/output_id/n for n in ['requirements.json','generated.json','area_ranges.json','matching.json','matching_failure.json','state.json',*[key+'.json' for key in AUXILIARY_PATHS]])
    require(not protected.intersection(p.resolve() for p in destinations),'Preprocessing output must not overwrite original input files')
    fingerprint=digest(dict(manifest=data,sources=sources,time_limit_s=time_limit_s,new_matching_version=new_matching_version,
                            objective_version=OBJECTIVE_VERSION,geometry_version=GEOMETRY_VERSION))
    def populate(stage):
        prepared=[];summaries=[]
        for row in normalized:
            case=row['case_id'];output_id=row.get('id',case)
            identity={key:row[key] for key in ('case_id','id','model_id','trial_id') if key in row}
            try:
                if 'input_error' in row:
                    prepared.append(dict(identity,input_error=row['input_error']))
                    summaries.append(dict(identity,status='input_error',error=row['input_error']));continue
                artifact=run_case(row['requirements'],row['generated'],row.get('area_ranges'),stage/output_id,
                                  case_id=case,time_limit_s=time_limit_s,matching_path=row.get('matching'),
                                  new_matching_version=new_matching_version,
                                  context_paths={key:row[key] for key in AUXILIARY_PATHS if key in row})
                if artifact.get('frozen'):
                    dest=dict(identity,requirements=f'{output_id}/requirements.json',generated=f'{output_id}/generated.json',matching=f'{output_id}/matching.json')
                    if row.get('area_ranges'):dest['area_ranges']=f'{output_id}/area_ranges.json'
                    for key in AUXILIARY_PATHS:
                        if key in row:dest[key]=f'{output_id}/{key}.json'
                    prepared.append(dest)
                    summaries.append(dict(identity,matching_id=artifact['matching_id'],status=artifact['solver']['primary_status'],
                                          objective=artifact['objective'],tie_break_complete=artifact['solver']['tie_break_complete'],
                                          reused_supplied_matching=bool(row.get('matching')) and not new_matching_version))
                else:
                    prepared.append(dict(identity,input_error=artifact['error']['message']))
                    summaries.append(dict(artifact,**identity))
            except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
                prepared.append(dict(identity,input_error=str(exc)))
                summaries.append(dict(identity,status='invalid_input',error=str(exc)))
            print(output_id,summaries[-1]['status'],flush=True)
        write_once(stage/'manifest.json',dict(schema='evaluation_batch/1.0',items=prepared))
        write_once(stage/'summary.json',dict(results=summaries))
        return 2 if any('input_error' in row for row in prepared) else 0
    return transaction(output,fingerprint,populate)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    one=sub.add_parser('match');one.add_argument('--requirements',type=Path,required=True)
    one.add_argument('--generated',type=Path,required=True);one.add_argument('--area-ranges',type=Path)
    one.add_argument('--matching',type=Path,help='Frozen matching JSON to validate and reuse by default')
    one.add_argument('--spatial-context',type=Path,help='Optional spatial_context/1.0 JSON for O5 matching')
    one.add_argument('--validity-config',type=Path,help='Optional spatial_validity_config/1.0 JSON')
    many=sub.add_parser('batch');many.add_argument('--manifest',type=Path,required=True)
    for command in [one,many]:
        command.add_argument('--output',type=Path,required=True)
        command.add_argument('--time-limit',type=float,default=60.0)
        command.add_argument('--new-matching-version',action='store_true',help='Explicitly ignore supplied matching and re-solve in a new output directory')
    args=parser.parse_args()
    try:
        if args.command=='batch':return batch(args.manifest,args.output,args.time_limit,new_matching_version=args.new_matching_version)
        ctx_paths = {
            k: v
            for k, v in (('spatial_context', args.spatial_context), ('validity_config', args.validity_config))
            if v is not None
        }
        protected={p.resolve() for p in [args.requirements,args.generated,args.area_ranges,args.matching,args.spatial_context,args.validity_config] if p}
        require(not any((args.output/n).resolve() in protected for n in ['requirements.json','generated.json','area_ranges.json','matching.json','matching_failure.json','state.json','spatial_context.json','validity_config.json']),
                'Preprocessing output must not overwrite original input files')
        result=run_case(args.requirements,args.generated,args.area_ranges,args.output,time_limit_s=args.time_limit,
                        matching_path=args.matching,new_matching_version=args.new_matching_version,
                        context_paths=ctx_paths or None)
        print(json.dumps(result,ensure_ascii=False));return 0 if result.get('frozen') else 2
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
        print(json.dumps(dict(status='invalid_input',error=str(exc)),ensure_ascii=False),file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
