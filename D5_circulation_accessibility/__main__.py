"""Unified manifest entry point for D5 objective evaluation (model-directory agnostic)."""
from pathlib import Path
import argparse
import html
import json
import sys
from urllib.parse import quote
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from preprocessing.storage import read,write_once
from preprocessing.geometry_rules import require
from .evaluator import objective,summarize


def failed_item(case_id, folder, exc):
    """Record per-case execution failure on disk without overwriting existing frozen results or fabricating zero design scores."""
    row=dict(id=case_id,status=getattr(exc,'code',None) or 'evaluation_error',
             reason=str(exc),error_type=type(exc).__name__,
             criteria_scores_0_1=dict(O1=None,O2=None),score_0_1=None,score_0_5=None,
             objective_mean_01=None)
    result_path=folder/'d5_result.json'
    row['partial_result_preserved']=result_path.is_file()
    row['result_file']='d5_result.json'
    write_once(folder/'error.json',row)
    if not result_path.exists():
        write_once(result_path,dict(schema='dimension_execution_error/1.0',dimension='D5',
                                   evaluation_scope='unavailable',calculation_completed=False,**row))
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='command',required=True)
    one=subs.add_parser('objective');one.add_argument('--units',type=Path,required=True);one.add_argument('--config',type=Path,required=True)
    batch=subs.add_parser('batch');batch.add_argument('--manifest',type=Path,required=True);batch.add_argument('--config',type=Path,required=True)
    summary=subs.add_parser('summarize');summary.add_argument('--objective',type=Path,required=True)
    for sub in [one,batch,summary]:sub.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    require(not a.output.resolve().is_relative_to(Path(__file__).resolve().parent),'Output directory must be outside the D5 source directory')
    if a.command=='objective':objective(read(a.units),a.output,read(a.config));return
    if a.command=='summarize':write_once(a.output,summarize(read(a.objective)));return
    manifest=read(a.manifest);require(manifest.get('schema')=='d5_batch/1.0','Expected unified d5_batch/1.0 manifest')
    items=manifest['items'];ids=[i['id'] for i in items]
    require(len(ids)==len(set(ids)) and all(isinstance(x,str) and x and not any(c in x for c in '/\\:') and x not in {'.','..'} for x in ids),'Duplicate or unsafe case IDs')
    require(not a.output.exists() or not any(a.output.iterdir()),'Batch output must be written to a new empty directory')
    manifest_root=a.manifest.resolve().parent
    rows=[]
    for item in items:
        folder=a.output/item['id']
        try:
            rel=item['units']
            require(isinstance(rel,str) and rel.strip() and not Path(rel).is_absolute() and '..' not in Path(rel).parts,'Manifest units path must be a safe relative path')
            units_path=(manifest_root/rel).resolve()
            require(units_path.is_relative_to(manifest_root),'Manifest units path escapes manifest directory')
            obj=objective(read(units_path),folder,read(a.config));result=summarize(obj)
            rows.append(dict(id=item['id'],status=result['status'],criteria_scores_0_1=result.get('criteria_scores_0_1',{}),score_0_1=result.get('score_0_1'),score_0_5=result.get('score_0_5'),objective_mean_01=result.get('objective_mean_01'),entry_status=obj['entry_result']['status'],reason=obj['entry_result'].get('reason'),opening_category=obj['opening_category']))
        except Exception as exc:
            # Isolate input schema and geometry errors to the current case; do not swallow interrupts or system exits.
            rows.append(failed_item(item['id'],folder,exc))
    write_once(a.output/'summary.json',dict(schema='d5_batch_result/1.0',evaluation_scope='independent_layouts',results=rows))
    table=[]
    for r in rows:
        scores=r.get('criteria_scores_0_1') or {}
        fields=[r['id'],r['status'],scores.get('O1'),scores.get('O2'),r.get('entry_status'),r.get('reason')]
        cells=''.join('<td>'+html.escape(str(x))+'</td>' for x in fields)
        href=html.escape(quote(str(r['id']),safe='')+'/index.html',quote=True)
        table.append('<tr>'+cells+f'<td><a href="{href}">View evidence</a></td></tr>')
    (a.output/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>D5 Objective Evaluation</title><style>body{font:16px/1.8 sans-serif;margin:35px}table{border-collapse:collapse}td,th{padding:10px;border:1px solid #ddd}</style><h1>D5 Circulation &amp; Accessibility · Objective Evaluation</h1><p>O1: spatial reachability rate; O2: independent life-task reachability rate. This table is a per-case index and does not aggregate batch or model means.</p><table><tr><th>Case</th><th>Status</th><th>O1</th><th>O2</th><th>Entry</th><th>Reason</th><th>Evidence</th></tr>'+''.join(table)+'</table></html>',encoding='utf-8')
    print(json.dumps(dict(output=a.output.name,cases=len(rows),status_counts={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})}),ensure_ascii=False))
    if any(r['status'] not in {'complete','objective_complete','not_applicable'} for r in rows):raise SystemExit(2)


if __name__=='__main__':main()
