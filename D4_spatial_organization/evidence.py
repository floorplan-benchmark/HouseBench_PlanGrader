"""Diagnostic functional zoning and geometric adjacency evidence for D4 spatial organization."""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as PlotPath
from shapely.geometry import shape
from shapely.geometry.polygon import orient
from preprocessing.frozen import digest
from preprocessing.storage import write_once

PALETTE = dict(living='#E7CC91', dining='#E7CC91', kitchen='#DDB0A7', bedroom='#B7CDB5',
               study='#AAC9D0', corridor='#DDDCD3', bathroom='#ADC9DE', balcony='#C6DDBD',
               laundry='#ADC9DE', storage='#CBC1D3')


def draw_poly(ax, poly, face, alpha=1, edge='#343B42', hatch=None):
    parts = list(poly.geoms) if hasattr(poly, 'geoms') else [poly]
    for part in parts:
        if part.is_empty or part.geom_type != 'Polygon':
            continue
        part = orient(part, sign=1.)
        vertices = []
        codes = []
        for ring in [part.exterior, *part.interiors]:
            pts = list(ring.coords)
            vertices.extend(pts)
            codes.extend([PlotPath.MOVETO] + [PlotPath.LINETO] * (len(pts) - 2) + [PlotPath.CLOSEPOLY])
        ax.add_patch(PathPatch(PlotPath(vertices, codes), facecolor=face, edgecolor=edge, linewidth=1.1, alpha=alpha, hatch=hatch))


def facts(packet, obj):
    visuals = {u['id']: f'U{i+1:02d}' for i, u in enumerate(packet['units'])}
    rooms = [dict(id=visuals[u['id']], functions=obj['functions'][u['id']],
                  geometry=u['geometry'], raw_geometry=u['raw_geometry'] if u['invalid_reason'] else None,
                  attributes={k: visuals.get(v, v) if isinstance(v, str) else v for k, v in u.get('attributes', {}).items()},
                  validity=obj.get('spatial_validity',packet['spatial_validity'])['units'][u['id']]['status'],
                  structurally_supported=u['id'] not in packet.get('dwelling_integrity',{}).get('excluded_unit_ids',[])) for u in packet['units']]
    edges = [dict(room_ids=[visuals[x] for x in e['units']], meaning='geometry_only_not_passage') for e in packet['adjacency']]
    conflicts = [dict(room_ids=[visuals[x] for x in p['room_ids']], intersection_area=p['intersection_area'],
                      geometry=p['intersection_geometry']) for p in packet['spatial_validity']['pairs'] if p['status'] == 'conflict']
    return [dict(id='layout', kind='functional_layout', value=dict(rooms=rooms, coordinate_unit=packet['coordinates']['unit'])),
            dict(id='adjacency', kind='actual_adjacency', value=edges),
            dict(id='validity', kind='whole_spatial_validity', value=dict(conflicts=conflicts,
                 detached_room_ids=[visuals[x] for x in packet.get('dwelling_integrity',{}).get('excluded_unit_ids',[])],
                 whole_dwelling_failed=packet.get('dwelling_integrity',{}).get('whole_dwelling_failed',False),
                 invalid_room_ids=[visuals[u['id']] for u in packet['units'] if u['invalid_reason']])),
            dict(id='information_boundary', kind='information_boundary', value=dict(
                 entry_or_interior_openings_not_shown=True, observed_scope='geometry_and_declared_functions',
                 do_not_infer=['actual_passage', 'sound_insulation', 'pipe_efficiency', 'visibility_rank']))]


def render(packet, obj, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    visuals = {u['id']: f'U{i+1:02d}' for i, u in enumerate(packet['units'])}
    for graph_only in [False, True]:
        fig, ax = plt.subplots(figsize=(8, 8)); centers = {}
        for u in packet['units']:
            funcs = obj['functions'][u['id']]
            color = next((PALETTE[f] for f in funcs if f in PALETTE), '#DDDDDD')
            p = shape(u['geometry']) if u['geometry'] else None
            if p is not None and not p.is_empty:
                draw_poly(ax, p, '#F2F4F5' if graph_only else color, alpha=.85)
                centers[u['id']] = p.representative_point().coords[0]
            else:
                for raw in u['raw_geometry']:
                    if not raw:
                        continue
                    bad = shape(raw)
                    for part in getattr(bad, 'geoms', [bad]):
                        if part.is_empty:
                            continue
                        xy = np.asarray(part.exterior.coords)
                        ax.plot(xy[:, 0], xy[:, 1], color='#AB574A'); centers[u['id']] = xy[:-1].mean(axis=0)
        for p in packet['spatial_validity']['pairs']:
            if p['status'] == 'conflict':
                draw_poly(ax, shape(p['intersection_geometry']), 'none', edge='#9E4D48', hatch='////')
        if graph_only:
            components = {c['id']: shape(c['geometry']).representative_point().coords[0] for c in packet['components']}
            for edge in packet['adjacency']:
                a, b = [components[x] for x in edge['components']]
                ax.plot([a[0], b[0]], [a[1], b[1]], '-', color='#556F86', lw=1.3)
            for c in packet['components']:
                x, y = components[c['id']]
                unit_funcs = obj['functions'][c['unit_id']]
                primary_func = unit_funcs[0] if unit_funcs else 'unknown'
                ax.scatter([x], [y], s=160, color=PALETTE.get(primary_func, '#CCCCCC'), edgecolor='#435365', zorder=4)
        for uid, (x, y) in centers.items():
            ax.text(x, y, visuals[uid]+'\n'+'/'.join(obj['functions'][uid]), ha='center', va='center', fontsize=8, zorder=5)
        ax.autoscale_view(); ax.set_aspect('equal'); ax.invert_yaxis(); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
        ax.set_title('Actual geometry adjacency (no passage assumption)' if graph_only else 'Functional layout (no doors/windows)')
        name = 'd3_adjacency' if graph_only else 'd3_function_zones'
        fig.savefig(output/(name+'.png'), dpi=140, bbox_inches='tight')
        if graph_only:
            fig.savefig(output/(name+'.svg'), bbox_inches='tight')
        plt.close(fig)


def write_evidence(packet, obj, output):
    write_once(output/'d3_facts.json', dict(packet_id=packet['packet_id'], objective_id=obj['objective_id'], facts=facts(packet, obj)))
    write_once(output/'d3_function_zones.geojson', dict(type='FeatureCollection', features=[dict(type='Feature',
               geometry=u['geometry'], properties=dict(id=u['id'], functions=obj['functions'][u['id']],
               status=packet['spatial_validity']['units'][u['id']]['status'])) for u in packet['units']]))
    render(packet, obj, output)
    visual=obj['criteria']['O3']
    if visual.get('opening_topology'):
        write_once(output/'opening_topology.json',visual['opening_topology'])
    if visual.get('integration'):
        from .exposure import Visibility
        top=visual['opening_topology'];floor=shape(top['free_domain']);barriers=shape(top['remaining_barriers'])
        engine=Visibility(floor,barriers)
        evidence=max(visual['integration'],key=lambda r:np.max(r['observer_exposure_fractions']))
        ix=int(np.argmax(np.sum(evidence['observer_exposure_fractions'],axis=1)));point=evidence['observer_points'][ix]
        view=engine.polygon(point)
        fig,ax=plt.subplots(figsize=(8,8));draw_poly(ax,floor,'#f0f3ee',edge='#435365')
        draw_poly(ax,view,'#cde6df',edge='#579386',alpha=.65)
        for u in packet['units']:
            if 'bedroom' not in obj['functions'][u['id']] or not u['geometry']:continue
            g=shape(u['geometry'])
            if g.is_valid and not g.is_empty:
                draw_poly(ax,g,'none',edge='#626a92');draw_poly(ax,g.intersection(view),'#b89cc3',edge='none',alpha=.85)
                q=g.representative_point();ax.text(q.x,q.y,u['id'],ha='center',fontsize=9)
        for part in getattr(barriers,'geoms',[barriers]):
            if part.geom_type=='LineString':ax.plot(*part.xy,color='#33434b',linewidth=1)
        ax.scatter(*point,c='#c75435',s=35,zorder=5);ax.set_aspect('equal');ax.invert_yaxis()
        ax.set_title('Diagnostic observer with maximal summed bedroom exposure\nScore uses area average over ALL observers')
        fig.savefig(output/'visual_exposure.png',dpi=135,bbox_inches='tight');plt.close(fig)
