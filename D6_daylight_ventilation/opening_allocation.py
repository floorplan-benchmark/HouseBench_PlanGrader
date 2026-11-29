"""Shared physical-aperture area budget LP; paths represent area-resource allocation, not wind-pressure or airflow networks."""
from collections import defaultdict
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack
from shapely.geometry import shape
from preprocessing.frozen import digest
from .apertures import ventilating,optical,net_area,effective_supply_rows

VERSION='shared_opening_area_allocation/1.0'
TOL=1e-7  # Used solely for post-solve feasibility verification; never modifies geometry or scoring requirements.


class AllocationError(RuntimeError):
    pass


def contact_roundoff(plane,covering,t0,t1,z0,z1):
    # Only independently projected contact pieces of ONE source aperture, with
    # identical construction attributes, can receive this rounding certificate.
    parents={r['source_opening_id'] for r in covering}
    components={r['contact_component_id'] for r in covering}
    if None in parents or len(parents)!=1 or None in components or len(components)!=len(covering):
        return None
    if len({(r['fraction'],r['bottom'],r['top']) for r in covering})!=1:
        return None
    magnitude=max(1.,*(abs(x) for x in plane),*(abs(r[k]) for r in covering for k in ("lo","hi")))
    error=128*math.ulp(magnitude)
    if not 0<t1-t0<=error:
        return None
    if not all(min(abs(r["lo"]-t0),abs(r["hi"]-t1))<=error for r in covering):
        return None
    return dict(source_parent=next(iter(parents)),source_contact_ids=[r["id"] for r in covering],
        t_interval=[t0,t1],z_interval=[z0,z1],overlap_width_m=t1-t0,projection_roundoff_bound_m=error,
        withheld_area_m2=(t1-t0)*(z1-z0),rule="same_source_aperture_contact_endpoint_roundoff_128_ULP",
        capacity_assignment="conservative_zero_for_roundoff_atom",source_geometry_unchanged=True)


def physical_resources(model,eligible_ids,*,metric='O2',excluded_below_m=.5,audit=None):
    """Decompose coplanar (t, z) rectangles into non-overlapping patches so duplicate records never inflate capacity."""
    units={u['id']:u for u in model['units']}
    owners={z['id']:z['unit_id'] for z in model['zones']}
    balconies={z['id']:dict(unit_id=z['unit_id'],area_m2=shape(z['geometry']).area)
               for z in model['zones'] if units[z['unit_id']]['functions']==['Balcony']
               and units[z['unit_id']]['status']=='valid' and units[z['unit_id']].get('layout_eligible',True)}
    open_nodes={}
    for u in model['units']:
        if metric=='O2' and u.get('balcony_mode')=='open' and u['status']=='valid' and u.get('layout_eligible',True):
            node='OPEN_BALCONY:'+u['id'];open_nodes[u['id']]=node
            balconies[node]=dict(unit_id=u['id'],area_m2=net_area(model,u['id']))
    allowed=set(balconies)|{z for z,u in owners.items() if u in eligible_ids}|{'OUTSIDE'}
    planes=defaultdict(list)
    for o in (part for source in model['openings'] for part in effective_supply_rows(source)):
        if not (ventilating(o) if metric=='O2' else optical(o)):continue
        a,b=o.get('zone_a'),o.get('zone_b')
        if metric=='O2' and o.get('external_via_open_balcony'):
            bids=o.get('open_balcony_unit_ids',[])
            if len(bids)!=1 or bids[0] not in open_nodes:
                raise ValueError('Open-balcony opening is missing a unique balcony unit ownership')
            b=open_nodes[bids[0]]
        if a not in allowed or b not in allowed:continue
        if a not in balconies and b not in balconies and 'OUTSIDE' not in {a,b}:continue
        p,q=o['segment'];dx,dy=q[0]-p[0],q[1]-p[1];length=math.hypot(dx,dy)
        if length<=1e-10:continue
        ux,uy=dx/length,dy/length
        if ux< -1e-12 or abs(ux)<=1e-12 and uy<0:ux,uy=-ux,-uy
        key=tuple(round(x,8) for x in (ux,uy,-uy*p[0]+ux*p[1]))
        lo,hi=sorted(ux*v[0]+uy*v[1] for v in (p,q))
        bottom=o['sill_m'] if metric=='O2' else max(o['sill_m'],excluded_below_m)
        if bottom>=o['head_m']:continue
        planes[key].append(dict(lo=lo,hi=hi,bottom=bottom,top=o['head_m'],
                               source_opening_id=(o.get('source_opening') or {}).get('id'),
                               contact_component_id=o.get('contact_component_id'),
                               fraction=o['opening_fraction'] if metric=='O2' else 1.,ends=tuple(sorted((a,b))),id=o['id']))
    resources=[]
    for plane,rows in sorted(planes.items()):
        ts=sorted({v for r in rows for v in (r['lo'],r['hi'])});zs=sorted({v for r in rows for v in (r['bottom'],r['top'])})
        for t0,t1 in zip(ts,ts[1:]):
            for z0,z1 in zip(zs,zs[1:]):
                tm,zm=(t0+t1)/2,(z0+z1)/2
                covering=[r for r in rows if r['lo']<=tm<=r['hi'] and r['bottom']<=zm<=r['top']]
                if not covering:continue
                ends={r['ends'] for r in covering};fractions=[r['fraction'] for r in covering]
                if len(ends)!=1 or max(fractions)-min(fractions)>1e-9:
                    certificate=contact_roundoff(plane,covering,t0,t1,z0,z1)
                    if certificate:
                        if audit is not None:audit.append(certificate)
                        continue
                    raise ValueError('Conflicting hosts or operability on the same physical aperture patch; cannot double-allocate')
                spec=dict(plane=plane,t_interval=[t0,t1],z_interval=[z0,z1],nodes=list(next(iter(ends))))
                capacity=(t1-t0)*(z1-z0)*fractions[0]
                resources.append(dict(id='A_'+digest(spec)[:16],**spec,capacity_m2=capacity,
                                      opening_ids=sorted({r['id'] for r in covering})))
    for uid,node in sorted(open_nodes.items()):
        capacity=units[uid].get('attributes',{}).get('external_openable_area_m2')
        if capacity is None:raise ValueError('open_balcony_outer_clear_area_not_supplied')
        resources.append(dict(id='OPEN_'+uid,nodes=['OUTSIDE',node],capacity_m2=float(capacity),
                              opening_ids=[],basis='provided_external_openable_area_m2'))
    return resources,balconies


def supply_paths(resources,balcony_nodes,target):
    """Transit only through balconies; ordinary rooms cannot serve as exterior supply relays for other rooms."""
    edges=defaultdict(list)
    for r in resources:
        a,b=r['nodes'];edges[a].append((b,r['id']));edges[b].append((a,r['id']))
    found=[]
    def visit(node,seen,path,via):
        if node==target:
            found.append(dict(resource_ids=path,balcony_nodes=via));return
        for other,eid in sorted(edges[node]):
            if other in seen or other not in balcony_nodes and other!=target:continue
            visit(other,seen|{other},path+[eid],via+([other] if other in balcony_nodes else []))
    visit('OUTSIDE',{'OUTSIDE'},[],[])
    return found


def _matrix(rows,n):
    rr=[];cc=[];vv=[]
    for i,row in enumerate(rows):
        for j,v in row.items():
            if v:rr.append(i);cc.append(j);vv.append(v)
    return csr_matrix((vv,(rr,cc)),shape=(len(rows),n))


def solve_budget(resources,room_targets,balcony_nodes,*,reserve_balcony_area=True):
    """First maximize total normalized attainment, then select the leximin-fair solution on the optimal face."""
    rooms=sorted(room_targets);nq=len(rooms);qi={uid:i for i,uid in enumerate(rooms)}
    routes=[]
    for uid in rooms:
        for zone,need in sorted(room_targets[uid]['zone_demands'].items()):
            for path in supply_paths(resources,set(balcony_nodes),zone):
                routes.append(dict(kind='room',unit_id=uid,target=zone,**path))
    used_balconies={b for r in routes for b in r['balcony_nodes']}
    for b in sorted(used_balconies if reserve_balcony_area else []):
        for path in supply_paths(resources,set(balcony_nodes),b):
            routes.append(dict(kind='balcony_reserve',target=b,**path))
    n=nq+len(routes);eq=[];eqrhs=[];ub=[];ubrhs=[]
    for uid in rooms:
        for zone,need in sorted(room_targets[uid]['zone_demands'].items()):
            row={qi[uid]:-need}
            row.update({nq+j:1. for j,r in enumerate(routes) if r['kind']=='room' and r['unit_id']==uid and r['target']==zone})
            eq.append(row);eqrhs.append(0.)
    for resource in resources:
        ub.append({nq+j:1. for j,r in enumerate(routes) if resource['id'] in r['resource_ids']})
        ubrhs.append(resource['capacity_m2'])
    reserve_rules=[]
    for b in sorted(used_balconies if reserve_balcony_area else []):
        B=balcony_nodes[b]['area_m2']
        for uid in rooms:
            ids=[j for j,r in enumerate(routes) if r['kind']=='room' and r['unit_id']==uid and b in r['balcony_nodes']]
            if not ids:continue
            t=room_targets[uid];extra=max(t['required_m2'],t['rate']*(t['room_area_m2']+B))-t['required_m2']
            coefficient=extra/t['required_m2']
            row={nq+j:coefficient for j in ids}
            row.update({nq+j:-1. for j,r in enumerate(routes) if r['kind']=='balcony_reserve' and r['target']==b})
            ub.append(row);ubrhs.append(0.)
            reserve_rules.append(dict(balcony_node=b,unit_id=uid,full_use_additional_requirement_m2=extra,
                                      additional_m2_per_room_delivery_m2=coefficient))
    Aeq=_matrix(eq,n);beq=np.asarray(eqrhs);Aub=_matrix(ub,n);bub=np.asarray(ubrhs)
    bounds=[(0.,1.)]*nq+[(0.,None)]*len(routes)
    options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
    def lp(cost,ae=Aeq,be=beq,au=Aub,bu=bub,bd=None):
        result=linprog(cost,A_ub=au,b_ub=bu,A_eq=ae,b_eq=be,bounds=bd or bounds,method='highs',options=options)
        if not result.success:raise AllocationError('Aperture area allocation LP failed: '+result.message)
        return result
    if not rooms:
        return dict(version=VERSION,status='complete',scores={},resources=resources,allocations=[],optimal_score_sum=0.)
    cost=np.zeros(n);cost[:nq]=-1.;opt=lp(cost);total=float(sum(opt.x[:nq]))
    sumrow=csr_matrix(([1.]*nq,([0]*nq,list(range(nq)))),shape=(1,n))
    Aeq=vstack([Aeq,sumrow],format='csr');beq=np.append(beq,total)
    # Lock rooms that cannot be improved further before balancing the rest so zero-supply rooms do not drag down others.
    fixed={};rounds=0
    while len(fixed)<nq:
        rounds+=1;remaining=[i for i in range(nq) if i not in fixed]
        bd=list(bounds)
        for i,v in fixed.items():bd[i]=(v,v)
        fairness=_matrix([{i:-1.,n:1.} for i in remaining],n+1)
        fair=lp(np.r_[np.zeros(n),-1.],hstack([Aeq,csr_matrix((Aeq.shape[0],1))]),beq,
                vstack([hstack([Aub,csr_matrix((Aub.shape[0],1))]),fairness]),np.r_[bub,np.zeros(len(remaining))],bd+[(0.,1.)])
        level=float(np.clip(fair.x[-1],0,1));bd2=list(bd)
        for i in remaining:bd2[i]=(level,1.)
        locked=[]
        for i in remaining:
            c=np.zeros(n);c[i]=-1.;probe=lp(c,Aeq,beq,Aub,bub,bd2)
            if probe.x[i]<=level+1e-8:locked.append(i)
        if not locked:raise AllocationError('Cannot certify unique leximin allocation; refusing to emit unstable scores')
        for i in locked:fixed[i]=level
    final_bounds=list(bounds)
    for i,v in fixed.items():final_bounds[i]=(v,v)
    cost=np.zeros(n)
    for j,r in enumerate(routes):cost[nq+j]=len(r['resource_ids'])
    final=lp(cost,Aeq,beq,Aub,bub,final_bounds);x=final.x
    if np.max(np.abs(Aeq@x-beq),initial=0)>TOL or np.max(Aub@x-bub,initial=0)>TOL:
        raise AllocationError('Allocation witness failed conservation/capacity verification')
    scores={uid:float(np.clip(x[qi[uid]],0,1)) for uid in rooms}
    allocations=[dict(**r,allocated_m2=float(x[nq+j])) for j,r in enumerate(routes) if x[nq+j]>1e-10]
    usage=[dict(**r,used_m2=sum(a['allocated_m2'] for a in allocations if r['id'] in a['resource_ids'])) for r in resources]
    return dict(version=VERSION,status='complete',scores=scores,optimal_score_sum=total,
                resources=usage,allocations=allocations,balcony_reserve_rules=reserve_rules,
                fairness_rounds=rounds,max_capacity_violation_m2=float(max(0.,np.max(Aub@x-bub,initial=0))),
                interpretation='reference aperture area budget; no airflow or wind pressure',
                optimization='maximize_sum_normalized_room_supply_then_leximin_then_minimize_resource_use')


def allocate(model,records):
    ready={uid:r for uid,r in records.items() if r.get('room_required_area_m2') and not r.get('missing_inputs') and r['status']=='complete'}
    rounding=[]
    resources,balconies=physical_resources(model,set(ready),audit=rounding);targets={}
    for uid,r in ready.items():
        zones=[z for z in model['zones'] if z['unit_id']==uid]
        areas={z['id']:shape(z['geometry']).area for z in zones};total=sum(areas.values())
        if total<=0:raise ValueError('Target room has no valid positive-area zone components to allocate')
        targets[uid]=dict(required_m2=r['room_required_area_m2'],room_area_m2=r['room_area_m2'],rate=r['requirement_ratio'],
                          zone_demands={z:r['room_required_area_m2']*a/total for z,a in areas.items()})
    result=solve_budget(resources,targets,balconies)
    if rounding:result['roundoff_contact_atoms']=rounding
    return result
