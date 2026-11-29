"""CLI entry point for D4 spatial organization (objective, summarize, batch)."""
import argparse
from pathlib import Path, PurePosixPath
import re
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing.storage import read, write_once
from preprocessing.geometry_rules import require
from .evaluator import objective, summarize

_ABS_WIN_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\",;)\]}]+")
_ABS_POSIX_RE = re.compile(r"/(?:mnt|home|Users|tmp|var|opt|etc|root|usr)/[^\s'\",;)\]}]+")


def _clean_err(exc):
    out = str(exc)
    out = _ABS_WIN_RE.sub(lambda m: PurePosixPath(m.group(0).replace('\\', '/')).name or '<path>', out)
    out = _ABS_POSIX_RE.sub(lambda m: PurePosixPath(m.group(0)).name or '<path>', out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    o = subs.add_parser('objective')
    o.add_argument('--units', type=Path, required=True)
    o.add_argument('--config', type=Path)
    s = subs.add_parser('summarize')
    s.add_argument('--objective', type=Path, required=True)
    b = subs.add_parser('batch')
    b.add_argument('--manifest', type=Path, required=True)
    b.add_argument('--config', type=Path)
    for p in [o, s, b]:
        p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.is_symlink(), 'Output path must not be a symlink')
    require(
        not args.output.resolve().is_relative_to(Path(__file__).resolve().parent),
        'Cannot write results inside the D4 package directory',
    )
    if args.command == 'objective':
        objective(read(args.units), args.output, read(args.config) if args.config else None)
    elif args.command == 'summarize':
        write_once(args.output, summarize(read(args.objective)))
    else:
        manifest_path = args.manifest.resolve()
        manifest_root = manifest_path.parent
        manifest = read(manifest_path)
        require(manifest.get('schema') in {'d3_manifest/1.0', 'd4_manifest/1.0'}, 'Invalid D4 batch manifest schema')
        ids = [r['id'] for r in manifest['cases']]
        require(
            len(set(ids)) == len(ids) and all(isinstance(x, str) and x and not any(c in x for c in '/\\:') and x not in {'.', '..'} for x in ids),
            'Duplicate or invalid case ID in manifest',
        )
        require(not args.output.exists() or not any(args.output.iterdir()), 'Batch output must be a new empty directory')
        rows = []
        for row in manifest['cases']:
            folder = args.output / row['id']
            result_path = f"{row['id']}/d4_result.json"
            try:
                units_rel = row.get('units')
                require(isinstance(units_rel, str) and bool(units_rel.strip()), 'Manifest units path must be a non-empty string')
                rel_p = Path(units_rel)
                require(not rel_p.is_absolute() and '..' not in rel_p.parts, 'Manifest units path must be a safe relative path')
                units_path = (manifest_root / rel_p).resolve()
                require(units_path.is_relative_to(manifest_root), 'Manifest units path escapes manifest directory')
                obj = objective(read(units_path), folder, read(args.config) if args.config else None)
                result = summarize(obj)
                write_once(folder / 'd3_result.json', result)
                write_once(folder / 'd4_result.json', result)
                rows.append(dict(
                    id=row['id'],
                    status=result['status'],
                    criteria_scores_0_1=result['criteria_scores_0_1'],
                    score_0_1=result['score_0_1'],
                    score_0_5=result['score_0_5'],
                    unresolved_metrics=result.get('unresolved_metrics', []),
                    result_path=result_path,
                ))
            except Exception as exc:
                # Record unexpected numerical/structural errors per case without swallowing interrupts or process exits.
                error = dict(
                    schema='dimension_execution_error/1.0',
                    dimension='D4',
                    dimension_key='functional_organization',
                    display_index=4,
                    id=row['id'],
                    case_id=row['id'],
                    status='evaluation_error',
                    score_0_1=None,
                    score_0_5=None,
                    criteria_scores_0_1={key: None for key in ['O1', 'O2', 'O3']},
                    criterion_status={key: 'evaluation_error' for key in ['O1', 'O2', 'O3']},
                    error_type=type(exc).__name__,
                    error_code=getattr(exc, 'code', 'evaluation_error'),
                    reason=_clean_err(exc),
                    evaluation_mode='execution_error',
                )
                write_once(folder / 'error.json', error)
                for name in ['d4_result.json', 'd3_result.json']:
                    if not (folder / name).exists():
                        write_once(folder / name, error)
                rows.append(dict(error, result_path=result_path))
        write_once(args.output / 'summary.json', dict(schema='d3_batch_result/1.0', evaluation_scope='independent_layouts', results=rows))
        if any(r['status'] not in {'complete', 'not_applicable'} for r in rows):
            raise SystemExit(2)


if __name__ == '__main__':
    main()
