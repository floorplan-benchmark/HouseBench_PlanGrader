"""Single-case and batch CLI for D2 requirement satisfaction; exit codes reflect execution status only without model-level aggregation."""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import sys

# Disable bytecode generation during CLI execution.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from D2_requirement_satisfaction.evaluator import evaluate,PROTOCOL
from preprocessing.geometry_rules import EvaluationError, require

CODE_ROOT = Path(__file__).resolve().parent
_ABS_WIN_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\",;)\]}]+")
_ABS_POSIX_RE = re.compile(r"/(?:mnt|home|Users|tmp|var|opt|etc|root|usr)/[^\s'\",;)\]}]+")


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _sanitize_msg(text, roots=()):
    out = str(text)
    for root in roots:
        for variant in {str(root), Path(root).as_posix()}:
            if variant and variant in out:
                out = out.replace(variant, Path(root).name or '<path>')
    out = _ABS_WIN_RE.sub(lambda m: PurePosixPath(m.group(0).replace('\\', '/')).name or '<path>', out)
    out = _ABS_POSIX_RE.sub(lambda m: PurePosixPath(m.group(0)).name or '<path>', out)
    return out


def write(path, data, *, root=None):
    target = Path(path)
    if target.is_symlink():
        raise EvaluationError('Output file must not be a symlink')
    resolved = target.resolve()
    require(not resolved.is_relative_to(CODE_ROOT), 'Output path must be outside the D2_requirement_satisfaction code directory')
    if root is not None:
        root_resolved = Path(root).resolve()
        require(resolved.is_relative_to(root_resolved), 'Output path escapes batch output directory')
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def score_files(requirements, generated, area_ranges=None, matching=None,spatial_context=None,validity_config=None):
    try:
        return evaluate(read(requirements), read(generated), read(area_ranges) if area_ranges else None,
                        read(matching) if matching else None,read(spatial_context) if spatial_context else None,
                        read(validity_config) if validity_config else None)
    except (OSError, ValueError) as exc:
        return dict(dimension='D2', protocol_version=PROTOCOL, status='invalid_input', error=dict(metric=None,message=_sanitize_msg(exc)))


def batch(manifest_path, output):
    """Evaluate only inputs explicitly listed in the unified batch manifest without scanning model directories."""
    out_raw = Path(output)
    require(not out_raw.is_symlink(), 'Batch output directory must not be a symlink')
    data = read(manifest_path)
    require(isinstance(data,dict) and data.get('schema')=='evaluation_batch/1.0' and isinstance(data.get('items'),list), 'Batch manifest requires schema evaluation_batch/1.0 and an items list')
    require(data['items'] and all(isinstance(r,dict) for r in data['items']), 'Batch items must be a non-empty list of JSON objects')
    items=data['items'];case_ids=[r.get('case_id') for r in items]
    output_ids=[r.get('id',r.get('case_id')) for r in items]
    require(all(isinstance(i,str) and i and i not in {'.','..'} and '/' not in i and '\\' not in i and ':' not in i for i in case_ids), 'case_id must be a safe non-empty directory name')
    require(all(isinstance(i,str) and i and i not in {'.','..'} and not any(c in i for c in '/\\:') for i in output_ids),'Batch item id must be a safe non-empty directory name')
    require(len(set(output_ids))==len(output_ids),'Duplicate batch output id; multiple predictions for the same case_id must supply distinct ids')
    manifest_root=manifest_path.resolve().parent
    def path(value):
        require(isinstance(value,str) and bool(value.strip()), 'Input path must be a non-empty string')
        p=Path(value)
        require(not p.is_absolute() and '..' not in p.parts, 'Manifest input path must be a safe relative path')
        resolved=(manifest_root/p).resolve()
        require(resolved.is_relative_to(manifest_root), 'Manifest input path escapes manifest directory')
        return resolved
    # Protect all batch input paths before writing so outputs cannot overwrite any case input.
    protected={manifest_path.resolve()}
    for item in items:
        if 'input_error' in item: continue
        for key in ['requirements','generated','area_ranges','matching','spatial_context','validity_config']:
            value=item.get(key)
            if isinstance(value,str) and value.strip(): protected.add(path(value))
    output_root = Path(output).resolve()
    destinations=[output_root/'summary.json']+[output_root/i/'score.json' for i in output_ids]
    for dest in destinations:
        if dest.is_symlink() or dest.parent.is_symlink():
            raise EvaluationError('Batch output destination must not traverse a symlink')
        resolved_dest = dest.resolve()
        require(resolved_dest.is_relative_to(output_root), 'Batch output path escapes output directory')
        require(resolved_dest not in protected, 'Batch output paths must not overwrite input files')
    rows=[]
    for item,output_id in zip(items,output_ids):
        if 'input_error' in item:
            result=dict(dimension='D2',protocol_version=PROTOCOL,status='needs_data',error=dict(metric=None,message=_sanitize_msg(item['input_error'], [manifest_root, output_root])))
        else:
            try:
                req=read(path(item['requirements']));gen=read(path(item['generated']))
                require(isinstance(req,dict) and isinstance(gen,dict),'Requirements and generated JSON top-level values must be objects')
                require(req.get('case_id')==item['case_id'] and gen.get('case_id')==item['case_id'],'case_id mismatch between manifest entry and input JSON files')
                result=evaluate(req,gen,read(path(item['area_ranges'])) if item.get('area_ranges') else None,
                                read(path(item['matching'])) if item.get('matching') else None,
                                read(path(item['spatial_context'])) if item.get('spatial_context') else None,
                                read(path(item['validity_config'])) if item.get('validity_config') else None)
            except (OSError,ValueError,KeyError,TypeError) as exc:
                result=dict(dimension='D2',protocol_version=PROTOCOL,status='invalid_input',error=dict(metric=None,message=_sanitize_msg(exc, [manifest_root, output_root])))
        write(output_root/output_id/'score.json',result,root=output_root)
        row=dict(result);row.update(id=output_id,case_id=item['case_id']);rows.append(row)
        print(output_id,result.get('score_05',result.get('status')),flush=True)
    write(output_root/'summary.json',dict(evaluation_scope='independent_layouts',manifest_name=manifest_path.name,results=rows),root=output_root)
    return 2 if any('status' in r for r in rows) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    score = sub.add_parser('score', help='Evaluate a single case')
    score.add_argument('--requirements', required=True, type=Path)
    score.add_argument('--generated', required=True, type=Path)
    score.add_argument('--matching', required=True, type=Path, help='Frozen matching.json produced by unified preprocessing')
    score.add_argument('--area-ranges', type=Path, help='Optional area-label ratio ranges JSON, e.g. [{"area_label":"M","range":[0.0625,0.1111111111111111]}]')
    score.add_argument('--spatial-context',type=Path,help='Optional unified same-floor independent room spatial context; does not alter frozen matching')
    score.add_argument('--validity-config',type=Path,help='Optional spatial validity configuration (area tolerance and provenance)')
    many = sub.add_parser('batch', help='Evaluate a unified batch manifest (model-agnostic)')
    many.add_argument('--manifest', required=True, type=Path)
    for command in [score, many]: command.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        protected = [getattr(args, name, None) for name in ['requirements', 'generated', 'area_ranges', 'matching', 'manifest','spatial_context','validity_config']]
        if args.command == 'batch': return batch(args.manifest,args.output)
        require(args.output.resolve() not in [p.resolve() for p in protected if p], 'Output path must not overwrite any input file')
        payload = score_files(args.requirements,args.generated,args.area_ranges,args.matching,args.spatial_context,args.validity_config)
        write(args.output, payload)
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
        return 2 if 'status' in payload else 0
    except (EvaluationError, OSError, ValueError, KeyError, TypeError) as exc:
        payload = dict(dimension='D2', protocol_version=PROTOCOL, status=getattr(exc, 'code', 'invalid_input'),
                       error=dict(metric=getattr(exc, 'metric', None), message=str(exc)))
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        # Persist load/validation errors to the requested output path when safe so batch runners can inspect them.
        if args.command == 'score' and args.output.resolve() not in [p.resolve() for p in protected if p]:
            try: write(args.output, payload)
            except (EvaluationError, OSError): pass
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
