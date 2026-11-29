"""Planar connectivity diagnostics; this module outputs no O2 quality score or substitute rating."""
from collections import defaultdict,deque
from pathlib import Path
import json
from preprocessing.frozen import digest
from .apertures import effective_supply_rows

VERSION='planar_ventilation_support/1.0'
OUTSIDE='OUTSIDE'


def physical_openings(model):
    """Drawing fragments and duplicate overlapping records of the same source opening share a single physical capacity."""
    rows=model.get('openings',[]);parents={}
    excluded_zones={z for u in model['units'] if u.get('layout_eligible') is False for z in u.get('zone_ids',[])}
    def find(x):
        parents.setdefault(x,x)
        if parents[x]!=x:parents[x]=find(parents[x])
        return parents[x]
    for row in rows:
        ids=row.get('source_ids') or [row['id']]
        for x in ids:parents[find(x)]=find(ids[0])
    signatures={}
    for row in rows:
        if not row.get('segment'):continue
        key=(tuple(sorted(tuple(p) for p in row['segment'])),tuple(sorted(str(row.get(k)) for k in ['zone_a','zone_b'])))
        source=(row.get('source_ids') or [row['id']])[0]
        if key in signatures:parents[find(source)]=find(signatures[key])
        else:signatures[key]=source
    groups=defaultdict(list)
    for row in rows:groups[find((row.get('source_ids') or [row['id']])[0])].append(row)
    result=[]
    for members in groups.values():
        sources=sorted({x for r in members for x in (r.get('source_ids') or [r['id']])})
        pid='physical_'+digest(sources)[:16]
        useful=[];unknown=[];inactive=[]
        for row in members:
            ignored=('O2' in row.get('ignored_for',[]) or row.get('role')=='entry' or row.get('ignored_by_scenario') or
                     row.get('operability')=='fixed' or row.get('opening_fraction')==0 or
                     row.get('boundary_kind') in {'party_wall','core','sealed'} or row.get('invalid_host_unit_ids'))
            wrong_inner_door=(row['kind']=='door' and row.get('zone_b')==OUTSIDE and row.get('source_role')=='interior'
                              and not row.get('external_via_open_balcony'))
            ignored=ignored or wrong_inner_door or bool({row.get('zone_a'),row.get('zone_b')}&excluded_zones)
            ignored=ignored or bool(row.get('supply_exclusions')) and not effective_supply_rows(row)
            if row.get('metric_scope_exclusion'):
                # Metric-scope irrelevance does not prove physical blockage; retain unknown even if hosts are excluded by quality gates.
                unknown.append(row)
            elif row.get('invalid_reason')=='overlapping_aperture_semantics_conflict':unknown.append(row)
            elif ignored:inactive.append(row['id'])
            elif row['status']=='valid':useful.append(row)
            elif row['status']=='unknown':unknown.append(row)
            else:inactive.append(row['id'])
        endpoints=sorted({z for r in useful for z in [r.get('zone_a'),r.get('zone_b')] if z and z!=OUTSIDE})
        external=any(r.get('zone_b')==OUTSIDE or r.get('zone_a')==OUTSIDE for r in useful)
        # A single door cannot become an arbitrary multi-way junction via fragment hosts, nor can unknown clear spans guess which side is open.
        ambiguous=(not external and len(endpoints)>2) or (any(r.get('optical_extent_unknown') for r in useful) and len(endpoints)>(1 if external else 2))
        ambiguous=ambiguous or bool(useful) and (len({r['kind'] for r in members})>1 or any(r.get('operability')=='fixed' or r.get('role')=='entry' for r in members))
        status='unknown' if unknown or ambiguous else 'valid' if useful else 'inactive'
        result.append(dict(id=pid,source_ids=sources,normalized_opening_ids=[r['id'] for r in members],
            kind=members[0]['kind'],status=status,zone_ids=endpoints,external=external,
            possible_zone_ids=sorted({z for r in members for z in [r.get('zone_a'),r.get('zone_b')] if z and z!=OUTSIDE}),
            possible_external=external or any(r['kind']=='window' for r in members),
            declared_room_ids=sorted({u for r in members for u in r.get('declared_room_ids',[])}),
            geometry=[r.get('segment') for r in members if r.get('segment')],
            outward_normals=[r['outward_normal'] for r in useful if r.get('outward_normal')],
            inactive_fragments=inactive,known_fragments=[r['id'] for r in useful],
            metric_scope_exclusions=[r['metric_scope_exclusion'] for r in members if r.get('metric_scope_exclusion')],
            quality_excluded_zone_ids=sorted({z for r in members for z in [r.get('zone_a'),r.get('zone_b')] if z in excluded_zones}),
            reason='physical_opening_host_ambiguous' if ambiguous else 'unknown_opening_information' if unknown else None))
    return sorted(result,key=lambda x:x['id'])


class ConnectionQuery:
    """Integral residual flow network capped at 2 disjoint paths; both directions share unit capacity 1 per physical opening."""
    def __init__(self,zones,openings):
        self.capacity={};self.neighbors=defaultdict(set);self.sink=('sink','')
        self.physical={o['id']:o for o in openings}
        for zone in zones:self.neighbors[('room',zone)]
        for o in openings:
            inside=[z for z in o['zone_ids'] if z in zones]
            if not inside:continue
            gin,gout=('in',o['id']),('out',o['id'])
            self.add(gin,gout,1)
            for zone in inside:self.add(('room',zone),gin,2)
            if o['external']:
                terminal=('external',o['id']);self.add(gout,terminal,1);self.add(terminal,self.sink,1)
            else:
                for zone in inside:self.add(gout,('room',zone),2)
    def add(self,a,b,capacity):
        self.capacity[a,b]=capacity;self.neighbors[a].add(b);self.neighbors[b].add(a)
    def query(self,zone):
        source=('room',zone);res=dict(self.capacity);value=0
        for a,b in self.capacity:res.setdefault((b,a),0)
        while value<2:
            parent={source:None};queue=deque([source])
            while queue and self.sink not in parent:
                a=queue.popleft()
                for b in sorted(self.neighbors[a]):
                    if b not in parent and res.get((a,b),0)>0:parent[b]=a;queue.append(b)
            if self.sink not in parent:break
            b=self.sink
            while parent[b] is not None:
                a=parent[b];res[a,b]-=1;res[b,a]=res.get((b,a),0)+1;b=a
            value+=1
        used={(a,b):c-res[a,b] for (a,b),c in self.capacity.items() if c-res[a,b]>0}
        paths=[]
        for _ in range(value):
            parent={source:None};queue=deque([source])
            while queue and self.sink not in parent:
                a=queue.popleft()
                for b in sorted(self.neighbors[a]):
                    if b not in parent and used.get((a,b),0)>0:parent[b]=a;queue.append(b)
            if self.sink not in parent:raise RuntimeError('Cannot decompose integral connection witness')
            nodes=[];b=self.sink
            while parent[b] is not None:
                nodes.append(b);a=parent[b];used[a,b]-=1;b=a
            nodes.append(source);nodes.reverse()
            paths.append(dict(zone_ids=[n[1] for n in nodes if n[0]=='room'],
                              physical_opening_ids=[n[1] for n in nodes if n[0]=='in'],
                              external_terminal=next(n[1] for n in nodes if n[0]=='external')))
        reachable={source};queue=deque([source])
        while queue:
            a=queue.popleft()
            for b in self.neighbors[a]:
                if b not in reachable and res.get((a,b),0)>0:reachable.add(b);queue.append(b)
        cut=[o for o in self.physical if ('in',o) in reachable and ('out',o) not in reachable]
        if value==2:
            if set(paths[0]['physical_opening_ids']) & set(paths[1]['physical_opening_ids']):raise RuntimeError('Shared physical opening in disjoint witness')
            if paths[0]['external_terminal']==paths[1]['external_terminal']:raise RuntimeError('Repeated external terminal')
        return dict(max_connections_capped_at_two=value,dual_supported=value==2,paths=paths,
                    bottleneck_physical_openings=cut if value<2 else [],
                    interpretation='unit-capacity connection query, not airflow')


def reachable_terminals(zone,zones,openings):
    neighbors=defaultdict(set);outside=defaultdict(set)
    for o in openings:
        if o['external']:
            for z in o['zone_ids']:outside[z].add(o['id'])
        else:
            for a in o['zone_ids']:
                for b in o['zone_ids']:
                    if a!=b:neighbors[a].add(b)
    seen={zone};queue=deque([zone]);terminals=set()
    while queue:
        a=queue.popleft();terminals.update(outside[a])
        for b in neighbors[a]:
            if b not in seen and b in zones:seen.add(b);queue.append(b)
    return sorted(terminals)



def diagnostics(model):
    zones={z['id']:z for z in model.get('zones',[])};physical=physical_openings(model)
    known=[o for o in physical if o['status']=='valid'];query=ConnectionQuery(zones,known);rows=[]
    for unit in model['units']:
        components=[]
        if unit['status']=='valid' and unit.get('layout_eligible',True):
            for zid in unit['zone_ids']:
                direct=sorted(o['id'] for o in known if o['external'] and zid in o['zone_ids'])
                witness=query.query(zid);reachable=reachable_terminals(zid,zones,known)
                components.append(dict(zone_id=zid,direct_supported=bool(direct),direct_external_terminals=direct,
                    dual_branch=witness,reachable_external_terminals=reachable,
                    single_branch_indirect_support=bool(reachable) and not (direct or witness['dual_supported'])))
        rows.append(dict(unit_id=unit['id'],components=components))
    return dict(unit_results=rows,network=dict(zone_ids=sorted(zones),physical_openings=physical),
                notice='connectivity evidence only; no ventilation score, pressure or airflow')
