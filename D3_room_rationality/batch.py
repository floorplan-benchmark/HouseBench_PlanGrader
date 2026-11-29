"""Batch runner over unified case manifests without model-specific assumptions."""
from pathlib import Path, PurePosixPath
import re
from preprocessing.geometry_rules import require
from preprocessing.storage import read, write_once
from .evaluator import objective, summarize

_ABS_WIN_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\",;)\]}]+")
_ABS_POSIX_RE = re.compile(r"/(?:mnt|home|Users|tmp|var|opt|etc|root|usr)/[^\s'\",;)\]}]+")


def _clean_err(exc):
    out = str(exc)
    out = _ABS_WIN_RE.sub(lambda m: PurePosixPath(m.group(0).replace('\\', '/')).name or '<path>', out)
    out = _ABS_POSIX_RE.sub(lambda m: PurePosixPath(m.group(0)).name or '<path>', out)
    return out


def run(manifest_path, output, config=None, validity_config=None):
    manifest_path = Path(manifest_path).resolve()
    manifest = read(manifest_path)
    out_raw = Path(output)
    require(not out_raw.is_symlink(), 'Batch output directory must not be a symlink')
    output = out_raw.resolve()
    require(manifest.get('schema') in {'d2_manifest/1.0', 'd3_manifest/1.0'}, 'Invalid batch manifest schema')
    require(not output.is_relative_to(Path(__file__).resolve().parent), 'Cannot write batch results inside the D3 package directory')
    require(not output.exists() or not any(output.iterdir()), 'Batch output must be a new empty directory')
    ids = [r['id'] for r in manifest['cases']]
    require(
        len(set(ids)) == len(ids) and all(isinstance(x, str) and x not in {'.', '..'} and x and not any(c in x for c in '/\\:') for x in ids),
        'Duplicate or invalid case ID in manifest',
    )
    manifest_root = manifest_path.parent
    results = []
    for row in manifest['cases']:
        folder = output / row['id']
        result_path = f"{row['id']}/d3_result.json"
        try:
            units_rel = row.get('units')
            require(isinstance(units_rel, str) and bool(units_rel.strip()), 'Manifest units path must be a non-empty string')
            rel_p = Path(units_rel)
            require(not rel_p.is_absolute() and '..' not in rel_p.parts, 'Manifest units path must be a safe relative path')
            units_path = (manifest_root / rel_p).resolve()
            require(units_path.is_relative_to(manifest_root), 'Manifest units path escapes manifest directory')
            packet = read(units_path)
            obj = objective(packet, folder / 'objective', config, validity_config)
            summary = summarize(obj)
            write_once(folder / 'summary.json', summary)
            write_once(folder / 'd3_result.json', summary)
            results.append(dict(
                id=row['id'],
                status=summary['status'],
                criteria=summary['criteria_scores_0_1'],
                matching_id=summary['matching_id'],
                score_0_1=summary['score_0_1'],
                score_0_5=summary['score_0_5'],
                evaluation_mode=summary['evaluation_mode'],
                dimension_gate=obj.get('dimension_gate'),
                result_path=result_path,
            ))
        except Exception as exc:
            # Record per-case input/computation errors without swallowing interrupts or treating runtime failures as zero design scores.
            error = dict(
                schema='dimension_execution_error/1.0',
                dimension='D3',
                dimension_key='room_rationality',
                display_index=3,
                id=row['id'],
                case_id=row['id'],
                status='evaluation_error',
                score_0_1=None,
                score_0_5=None,
                criteria_scores_0_1={key: None for key in ['O1', 'O2']},
                criterion_status={key: 'evaluation_error' for key in ['O1', 'O2']},
                error_type=type(exc).__name__,
                error_code=getattr(exc, 'code', 'input_or_processing_error'),
                reason=_clean_err(exc),
                evaluation_mode='execution_error',
            )
            write_once(folder / 'error.json', error)
            for name in ['d3_result.json', 'summary.json']:
                if not (folder / name).exists():
                    write_once(folder / name, error)
            results.append(dict(
                id=row['id'],
                status='input_or_processing_error',
                result_status='evaluation_error',
                score_0_1=None,
                score_0_5=None,
                error_type=error['error_type'],
                error_code=error['error_code'],
                error=_clean_err(exc),
                result_path=result_path,
            ))
    result = dict(schema='d2_batch/1.0', evaluation_scope='independent_layouts', results=results)
    write_once(output / 'summary.json', result)
    return result
