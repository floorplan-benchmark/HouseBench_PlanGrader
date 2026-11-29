"""Exact unit-cost semantic Graph Edit Distance (GED); correspondence serves strictly as internal GT graph evidence and never uses requirement matching."""
import math
from ortools.sat.python import cp_model
from preprocessing.geometry_rules import require


def validate_graph(g):
    nodes=g['nodes'];ids=[x['id'] for x in nodes]
    require(len(set(ids))==len(ids) and all(isinstance(i,str) and i for i in ids),'Invalid or duplicate graph node id')
    require(all(isinstance(x.get('type'),str) and x['type'] for x in nodes),'Missing graph node semantic type')
    pairs=[]
    for e in g['edges']:
        require(len(e)==2 and e[0]!=e[1] and set(e)<=set(ids),'Graph is not a valid undirected simple graph')
        pairs.append(tuple(sorted(e)))
    require(len(set(pairs))==len(pairs),'Duplicate adjacency edge')
    return {x['id']:x['type'] for x in nodes},sorted(pairs)


def distance(gt,pred,config):
    ta,ea=validate_graph(gt);tb,eb=validate_graph(pred)
    a,b=sorted(ta),sorted(tb);n,m=len(a),len(b);upper=n+m+len(ea)+len(eb)
    require(upper>0,'GT graph must not be empty')
    require(max(n,m)<=config['max_rooms'],'Room count exceeds the frozen GED computation budget',code='evaluation_error')
    require(2*len(ea)*len(eb)<=config['max_edge_match_variables'],'GED edge-matching variable count exceeds the frozen budget',code='evaluation_error')
    model=cp_model.CpModel();x={(i,j):model.new_bool_var(f'x_{ii}_{jj}') for ii,i in enumerate(a) for jj,j in enumerate(b)}
    for i in a:model.add(sum(x[i,j] for j in b)<=1)
    for j in b:model.add(sum(x[i,j] for i in a)<=1)
    # Since node substitution cost <= 1 and delete+insert cost = 2, pairing unmatched nodes never increases cost, so match cardinality can be fixed to the maximum.
    excluded=[j for j in b if tb[j]=="unknown"]
    for j in excluded:
        for i in a:model.add(x[i,j]==0)
    model.add(sum(x.values())==min(n,m-len(excluded)))
    common=[];by_source_edge={e:[] for e in ea};by_target_edge={e:[] for e in eb}
    incident={(i,j):[] for i in a for j in b}
    for u,v in ea:
        for r,s in eb:
            for j,k in [(r,s),(s,r)]:
                z=model.new_bool_var('edge_'+str(len(common)))
                model.add(z<=x[u,j]);model.add(z<=x[v,k]);model.add(z>=x[u,j]+x[v,k]-1);common.append(z)
                by_source_edge[(u,v)].append(z);by_target_edge[(r,s)].append(z)
                incident[u,j].append(z);incident[v,k].append(z)
    # These valid inequalities are implied by the one-to-one node bijection; adding them tightens the relaxation without changing feasible solutions or edit cost.
    for values in [*by_source_edge.values(),*by_target_edge.values()]:model.add(sum(values)<=1)
    degree_a={i:sum(i in edge for edge in ea) for i in a}
    degree_b={j:sum(j in edge for edge in eb) for j in b}
    for (i,j),values in incident.items():
        model.add(sum(values)<=min(degree_a[i],degree_b[j])*x[i,j])
    gain=sum((2-int(ta[i]!=tb[j]))*var for (i,j),var in x.items())+2*sum(common)
    model.maximize(gain)
    solver=cp_model.CpSolver();solver.parameters.max_time_in_seconds=config['max_time_seconds']
    solver.parameters.num_search_workers=config['num_search_workers'];solver.parameters.random_seed=config['random_seed']
    status=solver.solve(model);name=solver.status_name(status)
    if status not in {cp_model.OPTIMAL,cp_model.FEASIBLE}:
        return dict(status='evaluation_error',solver_status=name,ged=None,empty_edit_cost=upper,normalized=None,
                    reason='GED solver did not find a usable exact solution',elapsed_seconds=solver.wall_time)
    pairs={i:next((j for j in b if solver.value(x[i,j])),None) for i in a}
    k=sum(j is not None for j in pairs.values());q=sum(ta[i]!=tb[j] for i,j in pairs.items() if j is not None)
    eb_set=set(eb);ce=sum(pairs[u] is not None and pairs[v] is not None and tuple(sorted((pairs[u],pairs[v]))) in eb_set for u,v in ea)
    cost=upper-2*k+q-2*ce
    require(0<=cost<=upper and cost==upper-round(solver.objective_value),'GED solver objective does not match explicit edit cost formula',code='evaluation_error')
    lower=max(0,upper-int(math.floor(solver.best_objective_bound+1e-8)))
    exact=status==cp_model.OPTIMAL
    return dict(status='complete' if exact else 'evaluation_error',solver_status=name,ged=cost if exact else None,
                incumbent_ged=cost,ged_lower_bound=lower,ged_upper_bound=cost,empty_edit_cost=upper,
                normalized=1-cost/upper if exact else None,normalized_distance=cost/upper if exact else None,
                similarity_bounds=[1-cost/upper,1-lower/upper],
                gt_graph_correspondence=pairs,matched_nodes=k,type_substitutions=q,common_edges=ce,
                node_edits=n+m-2*k+q,edge_edits=len(ea)+len(eb)-2*ce,
                reason=None if exact else 'time_limit_without_optimality_proof',elapsed_seconds=solver.wall_time)
