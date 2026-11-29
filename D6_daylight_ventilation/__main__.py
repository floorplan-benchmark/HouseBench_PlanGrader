"""Unified input and batch entry point for D6 objective evaluation (model-directory agnostic)."""
import argparse
import html
import json
from pathlib import Path
import sys
from urllib.parse import quote
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from preprocessing.storage import read,write_once
from preprocessing.geometry_rules import require
from .evaluator import objective,summarize


def failed_item(case_id, folder, exc):
    """Record per-case execution failure on disk with null scores without overwriting existing frozen results."""
    row=dict(id=case_id,status=getattr(exc,'code',None) or 'evaluation_error',
             reason=str(exc),error_type=type(exc).__name__,
             criteria_scores_0_1=dict(O1=None,O2=None),score_0_1=None,score_0_5=None,
             objective_mean_01=None)
    result_path=folder/'d6_result.json'
    row['partial_result_preserved']=result_path.is_file()
    row['result_file']='d6_result.json'
    write_once(folder/'error.json',row)
    if not result_path.exists():
        write_once(result_path,dict(schema='dimension_execution_error/1.0',dimension='D6',
                                   evaluation_scope='unavailable',calculation_completed=False,**row))
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='command',required=True)
    one=subs.add_parser('objective');one.add_argument('--units',type=Path,required=True);one.add_argument('--config',type=Path,required=True)
    batch=subs.add_parser('batch');batch.add_argument('--manifest',type=Path,required=True);batch.add_argument('--config',type=Path,required=True)
    summary=subs.add_parser('summarize');summary.add_argument('--objective',type=Path,required=True)
    for sub in [one,batch,summary]:sub.add_argument('--output',type=Path,required=True)
    a=p.parse_args();require(not a.output.resolve().is_relative_to(Path(__file__).parent),'D6 output directory must be outside the implementation directory')
    if a.command=='objective':objective(read(a.units),a.output,read(a.config));return
    if a.command=='summarize':write_once(a.output,summarize(read(a.objective)));return
    manifest=read(a.manifest);require(manifest.get('schema')=='d6_batch/1.0','Batch manifest must use schema d6_batch/1.0')
    ids=[i['id'] for i in manifest['items']]
    require(len(ids)==len(set(ids)) and all(isinstance(x,str) and x and x not in {'.','..'} and not any(c in x for c in '/\\:') for x in ids),'Duplicate or unsafe case IDs')
    require(not a.output.exists() or not any(a.output.iterdir()),'Batch output must be written to a new empty directory')
    manifest_root=a.manifest.resolve().parent
    rows=[]
    for item in manifest['items']:
        dest=a.output/item['id']
        print('D6 '+item['id'],flush=True)
        try:
            rel=item['units']
            require(isinstance(rel,str) and rel.strip() and not Path(rel).is_absolute() and '..' not in Path(rel).parts,'Manifest units path must be a safe relative path')
            units_path=(manifest_root/rel).resolve()
            require(units_path.is_relative_to(manifest_root),'Manifest units path escapes manifest directory')
            obj=objective(read(units_path),dest,read(a.config));result=summarize(obj)
            rows.append(dict(id=item['id'],status=result['status'],criteria_scores_0_1=result.get('criteria_scores_0_1',{}),score_0_1=result.get('score_0_1'),score_0_5=result.get('score_0_5'),objective_mean_01=result.get('objective_mean_01'),outstanding_inputs=obj['outstanding_inputs']))
        except Exception as exc:
            # Isolate per-case input, geometry, or solver errors without interrupting subsequent cases; preserve manual interrupts.
            rows.append(failed_item(item['id'],dest,exc))
    write_once(a.output/'summary.json',dict(schema='d6_batch_result/1.0',evaluation_scope='independent_layouts',results=rows))
    body=[]
    for row in rows:
        scores=row.get('criteria_scores_0_1') or {}
        href=html.escape(quote(str(row['id']),safe='')+'/index.html',quote=True)
        body.append('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in [row['id'],row['status'],scores.get('O1'),scores.get('O2')])+f'<td><a href="{href}">Calculation basis &amp; aperture supply</a></td></tr>')
    (a.output/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>D6 Objective Evaluation</title><style>body{font:16px/1.9 sans-serif;max-width:1400px;margin:40px auto;padding:0 25px}td,th{border:1px solid #ddd;padding:12px}table{border-collapse:collapse;width:100%}</style><h1>D6 Daylight &amp; Ventilation · Objective Evaluation</h1><p>O1: window-to-floor area ratio attainment; O2: reference openable aperture area provision attainment. This table is a per-case index and does not aggregate batch or model means.</p><table><tr><th>Case</th><th>Status</th><th>O1</th><th>O2</th><th>Evidence</th></tr>'+''.join(body)+'</table></html>',encoding='utf-8')
    print(json.dumps(dict(output=a.output.name,status_counts={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})}),ensure_ascii=False))
    if any(r['status'] not in {'objective_complete','complete','not_applicable'} for r in rows):raise SystemExit(2)


if __name__=='__main__':main()
