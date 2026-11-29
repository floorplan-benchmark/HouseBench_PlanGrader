"""Structured facts and diagnostic figures for window-to-floor ratio and aperture supply; inter-zone links are never drawn as solved CFD streamlines."""
from copy import deepcopy
from pathlib import Path

import html
import json
import math

import numpy as np
from preprocessing.frozen import digest
from preprocessing.geometry_rules import require
from preprocessing.storage import write_once


def _clean(value):
    if isinstance(value,dict):return {k:_clean(v) for k,v in value.items() if 'score' not in k.lower() and k not in {'evidence','runtime_evidence','elapsed_seconds','source_sha256','volume_m3','height_m','discharge_coefficient','provision_ratio','ratio','allocation_certificate','allocated_opening_area_m2','credited_window_area_m2','unconstrained_inner_ratio'} and not k.endswith(('_path','_bin'))}
    if isinstance(value,list):return [_clean(v) for v in value]
    return deepcopy(value)


def facts(packet,obj,output_dir=None):
    from .geometry import build_model
    model=build_model(packet,obj['config'])
    require(model['model_id']==obj['environment_model_id'],'D6 geometry model digest does not match objective result')
    daylight=_clean(obj['criteria']['O1']);ventilation=_clean(obj['criteria']['O2'])
    return [
        dict(id='environment',kind='environmental_evidence',value=dict(reference_environment=_clean(obj['config']['environment']),construction=_clean(obj['config']['construction']),scale_quality=packet['scale_quality'],development_only=not obj.get('publication_eligible'),single_planar_state=True,not_regulatory_certification=True)),
        dict(id='layout',kind='functional_layout',value=dict(units=_clean(model['units']),zones=_clean(model['zones']),coordinate_unit='m',coordinate_frame='x_right_y_down',empty_layout=model['empty_layout'],dwelling_integrity=_clean(model.get('dwelling_integrity',{})))),
        dict(id='openings',kind='opening_evidence',value=_clean(model['openings'])),
        dict(id='daylight',kind='daylight_evidence',value=daylight),
        dict(id='ventilation',kind='ventilation_evidence',value=ventilation),
        dict(id='validity',kind='spatial_validity',value=deepcopy(packet['spatial_validity'])),
    ]


def _draw_poly(ax, poly, face, alpha=1, edge='#343B42', hatch=None):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as PlotPath
    from shapely.geometry.polygon import orient
    parts=list(poly.geoms) if hasattr(poly,'geoms') else [poly]
    for part in parts:
        if part.is_empty or part.geom_type!='Polygon':continue
        part=orient(part,sign=1.); vertices=[]; codes=[]
        for ring in [part.exterior,*part.interiors]:
            pts=list(ring.coords);vertices.extend(pts)
            codes.extend([PlotPath.MOVETO]+[PlotPath.LINETO]*(len(pts)-2)+[PlotPath.CLOSEPOLY])
        ax.add_patch(PathPatch(PlotPath(vertices,codes),facecolor=face,edgecolor=edge,linewidth=1.1,alpha=alpha,hatch=hatch))


def _base_axes(model,labels=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from shapely.geometry import shape
    fig,ax=plt.subplots(figsize=(9,8))
    for unit in model['units']:
        value=unit.get('geometry')
        if value:
            poly=shape(value)
            if not poly.is_empty:
                _draw_poly(ax,poly,'#eff0e9',edge='#53604c',alpha=.7)
                p=poly.representative_point();ax.text(p.x,p.y,(labels or {}).get(unit['id'],unit['id']),ha='center',va='center',fontsize=8,zorder=5)
    for wall in model.get('wall_segments',[]):
        xy=np.asarray(wall['segment']);ax.plot(xy[:,0],xy[:,1],color='#53604c',lw=1,zorder=4)
    for opening in model['openings']:
        if opening.get('segment') and opening.get('status')=='valid':
            xy=np.asarray(opening['segment']);color='#37879c' if opening['kind']=='window' else '#a1683a'
            ax.plot(xy[:,0],xy[:,1],color=color,lw=2.4,zorder=5)
    ax.set_aspect('equal');ax.invert_yaxis();ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
    return fig,ax


def cell_patch(poly):
    """Preserve interior holes of the analysis domain so subtracted columns are never shaded over."""
    from matplotlib.path import Path as PlotPath
    from matplotlib.patches import PathPatch
    from shapely.geometry.polygon import orient
    poly=orient(poly,sign=1.)
    vertices=[];codes=[]
    for ring in [poly.exterior,*poly.interiors]:
        points=list(ring.coords)
        vertices.extend(points)
        codes.extend([PlotPath.MOVETO]+[PlotPath.LINETO]*(len(points)-2)+[PlotPath.CLOSEPOLY])
    return PathPatch(PlotPath(vertices,codes))


def render_fields(model,obj,output,evidence_dir=None,labels=None):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Patch
    from shapely.geometry import shape
    output=Path(output);output.mkdir(parents=True,exist_ok=True);paths=[]
    if model['zones']:
        fig,ax=_base_axes(model,labels)
        state={r['unit_id']:r for r in obj['criteria']['O2'].get('unit_results',[])}
        import matplotlib.colors as colors
        import matplotlib.cm as cm
        cmap=plt.get_cmap('RdYlGn');norm=colors.Normalize(0,1)
        for zone in model['zones']:
            row=state.get(zone['unit_id']);value=row.get('score') if row else None
            color='#dce5e5' if labels else cmap(norm(value)) if value is not None else '#d4d9df'
            _draw_poly(ax,shape(zone['geometry']),color,alpha=.75)
        if labels:
            for uid,row in state.items():
                unit=next(u for u in model['units'] if u['id']==uid)
                if unit.get('geometry'):
                    p=shape(unit['geometry']).representative_point();a=row.get('available_room_opening_area_m2')
                    ax.text(p.x,p.y+.25,'opening area: '+('unknown' if a is None else f'{a:.3f} m²'),ha='center',fontsize=7,zorder=6)
            ax.set_title('Reference clear opening geometry | no objective score shown');name='opening_geometry.png'
        else:
            fig.colorbar(cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,label='Opening provision / reference requirement (capped at 1)')
            ax.set_title('Reference opening-area provision | NOT airflow or full compliance');name='opening_supply.png'
        fig.savefig(output/name,dpi=135,bbox_inches='tight');plt.close(fig);paths.append(name)
    fig,ax=_base_axes(model,labels);ax.set_title('Submitted geometry and openings')
    fig.savefig(output/'layout.png',dpi=135,bbox_inches='tight');plt.close(fig);paths.insert(0,'layout.png')
    return paths


def write_evidence(packet,obj,model,output):
    output=Path(output);physical=facts(packet,obj,output) if model is not None else []
    write_once(output/'d6_facts.json',dict(packet_id=packet['packet_id'],objective_id=obj['objective_id'],facts=physical))
    images=render_fields(model,obj,output) if model is not None else []
    rows=[];tables=[]
    for key,metric in obj['criteria'].items():
        value='unresolved' if metric['score'] is None else f'{metric["score"]:.4f}'
        rows.append('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in [key,value,metric['status'],metric.get('reason') or ''])+'</tr>')
        body=[]
        for row in metric.get('unit_results',[]):
            if key=='O1':details={k:row.get(k) for k in ['functions','reference_details','window_area_m2','credited_window_area_m2','floor_area_m2','ratio','required_ratio','meets_requirement','opening_ids','via_balcony_ids']}
            else:details={k:v for k,v in row.items() if k not in {'score','status','components'}}
            body.append('<tr>'+''.join('<td>'+html.escape(str(row.get(k,'—')))+'</td>' for k in ['unit_id','status','score'])+'<td><pre>'+html.escape(json.dumps(details,ensure_ascii=False,indent=2))+'</pre></td></tr>')
        tables.append(f'<h2>{key} Per-Room Evidence</h2><table><tr><th>Room</th><th>Status</th><th>Score</th><th>Window-to-Floor Ratio / Aperture Supply</th></tr>'+''.join(body)+'</table>')
    cards=''.join(f'<figure><img src="{name}"><figcaption>{name}</figcaption></figure>' for name in images)
    page='<!doctype html><html lang="en"><meta charset="utf-8"><title>D6 Reference Evaluation</title><style>body{font:16px/1.8 sans-serif;max-width:1400px;margin:32px auto;padding:0 24px;background:#f5f6f0;color:#243c39}table{width:100%;border-collapse:collapse;background:white}th,td{border:1px solid #d6dcd5;padding:12px;vertical-align:top}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}img{width:100%}.grid{display:grid;grid-template-columns:1fr 1fr}figure{margin:12px;padding:8px;background:white}@media(max-width:900px){.grid{display:block}}</style>'
    page+='<h1>D6 · '+html.escape(packet['case_id'])+'</h1><p>O1: 1/7 window-to-floor area ratio reference for bedrooms, living rooms, study rooms, and kitchens; enclosed balconies are evaluated via a serial/shared optical aperture-area proxy with glazed area below 0.5 m excluded (not an illuminance or code-compliance certification). O2: reference openable aperture area provision for living, dining, study, sanitary, and laundry spaces. Both metrics share window elevation geometry; windowless bathrooms retain natural potential scoring without inferring mechanical exhaust. Idealized fully openable reference windows are a uniform benchmark assumption, not measured daylight compliance, airflow rate, or cross-ventilation proof.</p>'
    page+='<table><tr><th>Criterion</th><th>Score</th><th>Status</th><th>Notes</th></tr>'+''.join(rows)+'</table><p><a href="d6_objective.json">Objective Record</a> · <a href="geometry_model.json">Analysis Geometry</a> · <a href="d6_result.json">Objective Summary</a></p><div class="grid">'+cards+'</div>'+''.join(tables)+'</html>'
    (output/'index.html').write_text(page,encoding='utf-8')
