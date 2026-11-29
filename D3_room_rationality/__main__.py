"""CLI entry point for `python -m D3_room_rationality` (objective, summarize, batch)."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing.storage import read, write_once
from preprocessing.geometry_rules import require
from D3_room_rationality.evaluator import objective, summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    obj = sub.add_parser('objective')
    obj.add_argument('--units', required=True, type=Path)
    obj.add_argument('--config', type=Path)
    summary = sub.add_parser('summarize')
    summary.add_argument('--objective', required=True, type=Path)
    batch = sub.add_parser('batch')
    batch.add_argument('--manifest', required=True, type=Path)
    batch.add_argument('--config', type=Path)
    for parser in [obj, batch]:
        parser.add_argument(
            '--validity-config',
            type=Path,
            help='Standalone spatial validity configuration, frozen separately from width grid settings',
        )
    for parser in [obj, summary, batch]:
        parser.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    require(
        not a.output.resolve().is_relative_to(Path(__file__).resolve().parent),
        'Cannot write results inside the D3 package directory',
    )
    if a.command == 'objective':
        objective(
            read(a.units),
            a.output,
            read(a.config) if a.config else None,
            read(a.validity_config) if a.validity_config else None,
        )
    elif a.command == 'batch':
        from D3_room_rationality.batch import run
        result = run(
            a.manifest,
            a.output,
            read(a.config) if a.config else None,
            read(a.validity_config) if a.validity_config else None,
        )
        if any(r['status'] == 'input_or_processing_error' for r in result['results']):
            raise SystemExit(2)
    else:
        write_once(a.output, summarize(read(a.objective)))


if __name__ == '__main__':
    main()
