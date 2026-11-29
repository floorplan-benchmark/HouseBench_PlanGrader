"""Structured facts, per-route SVG visualizations, and objective result preview; witness routes are not claimed to be shortest or mandatory."""
from pathlib import Path
from copy import deepcopy
import html
import json
from shapely.geometry import shape
from preprocessing.storage import write_once

COLORS={'living':'#e7d9b9','dining':'#edcfb7','kitchen':'#c8d8be','bedroom':'#bfcfd8','bathroom':'#cfc8df','balcony':'#d6dfc2','corridor':'#e8e5dc','storage':'#d5d8d4'}


def facts(packet,obj,output_dir=None):
    rooms=[]
    for u in packet['units']:
        rooms.append(dict(id=u['id'],functions=obj.get('functions',{}).get(u['id'],u['functions']),
                          geometry=u['geometry'],raw_geometry=u.get('raw_geometry') if u.get('invalid_reason') else None,
                          attributes=deepcopy(u.get('attributes',{})),validity=packet['spatial_validity']['units'][u['id']]['status']))
    result=[dict(id='layout',kind='functional_layout',value=dict(rooms=rooms,unit='m',axis='x_right_y_down'))]
    result.extend(deepcopy(obj['evidence']))
    context=packet['circulation_context']
    result.append(dict(id='information_boundary',kind='information_boundary',value=dict(
        opening_scope=context['opening_scope'],geometry_completeness=context['geometry_completeness'],
        obstacles_status=context['obstacles_status'],scale_quality=packet['scale_quality'],
        furniture_layout_provided=False,equipment_operation_points_provided=False,door_swing_provided=False,
        path_role='feasible_witness_not_proven_shortest',maximum_passable_diameter_computed=False,
        notice='Paths only certify traversability under the corresponding permissions; sampled polylines do not imply unavoidable detours or congestion.')))
    return result


def _rings(geom):
    if not geom:return []
    if geom['type']=='Polygon':return [geom['coordinates']]
    if geom['type']=='MultiPolygon':return geom['coordinates']
    return []


def render_svg(packet,obj,paths=(),targets=()):
    pts=[p for u in packet['units'] for g in ([u['geometry']] if u.get('geometry') else u.get('raw_geometry',[])) for part in _rings(g) for ring in part for p in ring]
    ctx=packet['circulation_context']
    pts.extend(p for o in ctx['openings'] for p in o['segment'])
    if not pts:pts=[[0,0],[1,1]]
    x0=min(p[0] for p in pts);y0=min(p[1] for p in pts);x1=max(p[0] for p in pts);y1=max(p[1] for p in pts)
    scale=670/max(x1-x0,y1-y0,1e-6);ox=(800-(x1-x0)*scale)/2;oy=(780-(y1-y0)*scale)/2
    def xy(p):return ((p[0]-x0)*scale+ox,(p[1]-y0)*scale+oy)
    def ringpath(parts):
        return ' '.join('M'+' L'.join(f'{x:.4f},{y:.4f}' for x,y in map(xy,r))+'Z' for part in parts for r in part)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="840" viewBox="0 0 800 840">','<rect width="800" height="840" fill="#fffefa"/>']
    for u in packet['units']:
        state=packet['spatial_validity']['units'][u['id']]['status'];funcs=obj.get('functions',{}).get(u['id'],[])
        color=next((COLORS[x] for x in funcs if x in COLORS),'#dedbd3') if state=='valid' else '#e9bcb8'
        geometries=[u['geometry']] if u.get('geometry') else u.get('raw_geometry',[])
        for geom in geometries:
            svg.append(f'<path d="{ringpath(_rings(geom))}" fill="{color}" fill-rule="evenodd" fill-opacity=".8" stroke="#53604d" stroke-width="1.7"/>')
        geom=u.get('geometry')
        if geom:
            poly=shape(geom)
            if not poly.is_empty:
                p=poly.representative_point();x,y=xy([p.x,p.y]);name=html.escape(u['id']+' · '+','.join(funcs))
                svg.append(f'<text x="{x:.3f}" y="{y:.3f}" font-size="12" text-anchor="middle" fill="#29382a">{name}</text>')
    for field in ['walls','fixed_obstacles']:
        for w in ctx[field]:svg.append(f'<path d="{ringpath(_rings(w["geometry"]))}" fill="#576150" fill-rule="evenodd"/>')
    for o in ctx['openings']:
        a,b=map(xy,[o['segment'][0],o['segment'][-1]])
        color='#3992ad' if o['kind']=='window' else '#ae682d' if o['role']=='entry' else '#557e37'
        svg.append(f'<path d="M{a[0]:.4f},{a[1]:.4f}L{b[0]:.4f},{b[1]:.4f}" fill="none" stroke="{color}" stroke-width="4"/>')
    for path in paths:
        if not path:continue
        d='M'+' L'.join(f'{x:.4f},{y:.4f}' for x,y in map(xy,path))
        svg.append(f'<path d="{d}" fill="none" stroke="#a83f3f" stroke-width="2.3" stroke-linecap="round"/>')
    for target in targets:
        x,y=xy(target['point']);svg.append(f'<circle cx="{x:.4f}" cy="{y:.4f}" r="3.5" fill="#ab433f"/>')
    if obj['entry_result'].get('point'):
        x,y=xy(obj['entry_result']['point']);svg.append(f'<circle cx="{x:.4f}" cy="{y:.4f}" r="5" fill="#6f512c"/>')
    svg.append('<text x="30" y="814" font-family="sans-serif" font-size="13" fill="#59644e">Green: interior opening; Brown: primary entry; Blue: window; Red: feasible witness route (not guaranteed shortest)</text></svg>')
    return '\n'.join(svg)


def write_evidence(packet,obj,output):
    output=Path(output)
    write_once(output/'d5_facts.json',dict(packet_id=packet['packet_id'],objective_id=obj['objective_id'],facts=facts(packet,obj)))
    write_once(output/'navigation_evidence.json',obj['navigation_evidence'])
    targets=[t for r in obj['criteria']['O1'].get('units',[]) for t in r['targets']]
    routes=[p['path'] for r in obj['criteria']['O1'].get('units',[]) for p in r['paths'] if p.get('status')=='pass']
    (output/'layout.svg').write_text(render_svg(packet,obj,routes,targets),encoding='utf-8')
    cards=[]
    for task in obj['criteria']['O2'].get('tasks',[]):
        candidate=next((c for c in task['candidates'] if c['status']=='pass'),None)
        paths=[q['path'] for stage in candidate['stages'] for q in stage['queries'] if q['status']=='pass'] if candidate else []
        filename='task_'+task['id']+'.svg'
        (output/filename).write_text(render_svg(packet,obj,paths),encoding='utf-8')
        cards.append(f'<article><h3>{html.escape(task["id"]+" · "+task["template"])}</h3><p>{html.escape(task["status"]+" · "+str(task["reason"]))}</p><img src="{filename}" alt="Task circulation witness"></article>')
    rows=[]
    for key,m in obj['criteria'].items():
        score='—' if m['score'] is None else f'{m["score"]:.4f}'
        rows.append(f'<tr><th>{key}</th><td>{score}</td><td>{html.escape(m["status"])}</td><td>{m.get("numerator","—")} / {m.get("denominator","—")}</td></tr>')
    title=html.escape('D5 · '+packet['case_id'])
    body=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title><style>body{{font:16px/1.8 sans-serif;background:#f6f6f0;color:#2b372c;margin:40px auto;max-width:1300px;padding:0 25px}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:12px;border:1px solid #ddd}}img{{max-width:100%;height:auto}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}article{{padding:22px;background:white;border:1px solid #ddd;border-radius:9px}}.intro{{display:grid;grid-template-columns:1fr 1fr;gap:24px}}@media(max-width:800px){{.grid,.intro{{grid-template-columns:1fr}}}}</style><h1>{title}</h1><p>Objective evaluation; scale quality: {html.escape(packet['scale_quality'])}; effective agent radius: {obj['config'].get('agent_radius_m','—')} m.</p><div class="intro"><img src="layout.svg" alt="Actual geometry and entry routes"><div><table><tr><th>Criterion</th><th>Score</th><th>Status</th><th>Passed / Denominator</th></tr>{''.join(rows)}</table><h2>Primary Entry</h2><p>{html.escape(str(obj['entry_result'].get('status'))+' · '+str(obj['entry_result'].get('reason')))}</p><p>Confirmed invalid rooms remain in the denominator with score zero; no furniture is placed, no doors are fabricated, and windows or voids are not treated as passages.</p><p><a href="d5_objective.json">Objective JSON</a> · <a href="d5_result.json">Objective Summary</a> · <a href="navigation_evidence.json">Openings &amp; Navigation Evidence</a></p></div></div><h2>Life Tasks and Selected Witness Routes</h2><div class="grid">{''.join(cards)}</div></html>'''
    (output/'index.html').write_text(body,encoding='utf-8')
