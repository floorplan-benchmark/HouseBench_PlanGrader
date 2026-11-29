"""Single CP-SAT matching pipeline: same-type one-to-one matching maximizing combined O2-O5 score."""
from collections import Counter, defaultdict
import math
import time

import ortools
from ortools.sat.python import cp_model
from shapely.errors import GEOSException

from .contracts import adjacency_modes
from .features import RoomContext
from .frozen import canonical, input_digests, seal
from .geometry_rules import EvaluationError, require, finite, GEOMETRY_VERSION

SCALE = 1_000_000_000
OBJECTIVE_VERSION = 'd1_o2_o5_sum_integer_v3'
# Same objective formula using wall-centerline rooms for O2-O4 when declared; net-room frame stays v3 so existing batches remain unaffected.
CENTERLINE_OBJECTIVE_VERSION = 'd1_o2_o5_sum_integer_v4_centerline'


def objective_version(frame):
    return CENTERLINE_OBJECTIVE_VERSION if frame == 'wall_centerline' else OBJECTIVE_VERSION


def semantic_orders(context):
    # Order requirements by intrinsic attributes and first-order relations; order generated rooms by normalized geometry.
    attrs={i:{k:v for k,v in r.items() if k!='id'} for i,r in context.rooms.items()}
    modes=adjacency_modes(context.req, context.edges)
    def requested_key(i):
        neighbors=[]
        for a,b in context.edges:
            if i in (a,b):
                edge_mode=modes.get(tuple(sorted((a,b))),'spatial')
                neighbors.append(('adjacent:'+edge_mode,canonical(attrs[b if a==i else a])))
        for (a,b),label in context.rels.items():
            if a==i: neighbors.append(('subject:'+label,canonical(attrs[b])))
            if b==i: neighbors.append(('object:'+label,canonical(attrs[a])))
        return canonical(attrs[i]),canonical(sorted(neighbors)),i
    q=sorted(context.rooms,key=requested_key)
    g=sorted(context.valid,key=lambda j:(context.valid[j]['type'],context.shapes[j].normalize().wkb_hex,j))
    return q,g


def solve_matching(req, gen, area_ranges=None, *, time_limit_s=60.0, spatial_context=None, validity_config=None):
    require(finite(time_limit_s) and time_limit_s>0, 'time_limit_s must be a positive finite number of seconds')
    context=RoomContext(req,gen,area_ranges,spatial_context=spatial_context,validity_config=validity_config)
    q_order,g_order=semantic_orders(context)
    rank={j:n for n,j in enumerate(g_order)}
    model=cp_model.CpModel()
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    solver.parameters.random_seed=0
    variables={(i,j):model.new_bool_var(f'x_{a}_{b}') for a,i in enumerate(q_order)
               for b,j in enumerate(g_order) if j in context.candidates[i]}
    for i in q_order: model.add(sum(v for (a,j),v in variables.items() if a==i)<=1)
    for j in g_order: model.add(sum(v for (i,b),v in variables.items() if b==j)<=1)
    rq=Counter(r['type'] for r in context.rooms.values())
    gn=Counter(r['type'] for r in context.valid.values())
    for label,n in rq.items():
        model.add(sum(v for (i,j),v in variables.items() if context.rooms[i]['type']==label)==min(n,gn[label]))
    # Linearize pairwise relation terms via Boolean products while keeping a single CP-SAT model.
    metric_terms=defaultdict(list);products={}
    for metric,assignments,value in sorted(context.terms,key=lambda t:(t[0],tuple((q_order.index(i),rank[j]) for i,j in t[1]))):
        coefficient=round(value*SCALE)
        if not coefficient: continue
        if len(assignments)==1: variable=variables[assignments[0]]
        else:
            key=tuple(sorted(assignments))
            if key not in products:
                x,y=(variables[p] for p in key)
                z=model.new_bool_var(f'z_{len(products)}')
                model.add(z<=x);model.add(z<=y);model.add(z>=x+y-1)
                products[key]=z
            variable=products[key]
        metric_terms[metric].append(coefficient*variable)
    metric_objectives={k:sum(metric_terms[k]) for k in ['O2','O3','O4','O5'] if k in context.enabled}
    objective=sum(metric_objectives.values())
    model.maximize(objective)
    started=time.monotonic();deadline=started+time_limit_s
    def run():
        remaining=deadline-time.monotonic()
        if remaining<=0: return cp_model.UNKNOWN
        solver.parameters.max_time_in_seconds=remaining
        return solver.solve(model)
    def read_pairs():
        return {i:next((j for j in g_order if (i,j) in variables and solver.value(variables[i,j])),None) for i in q_order}
    status=run()
    require(status in (cp_model.OPTIMAL,cp_model.FEASIBLE), 'CP-SAT failed to find a feasible matching within the time limit: '+solver.status_name(status),code='matching_failed')
    pairs=read_pairs();primary_status=solver.status_name(status)
    optimum=int(round(solver.objective_value));bound=float(solver.best_objective_bound)
    tie_complete=False
    if status==cp_model.OPTIMAL:
        model.add(objective==optimum)
        # Fix the primary objective, then break ties lexicographically by metric vector and canonical semantic/geometric order.
        # Reuse the same model and solver across all stages; never switch algorithms or re-match per metric.
        secondary=[('max',metric_objectives[k]) for k in ['O2','O3','O4','O5'] if k in metric_objectives]
        for i in q_order:
            row=[variables[i,j] for j in g_order if (i,j) in variables]
            choice=sum(rank[j]*variables[i,j] for j in g_order if (i,j) in variables)+len(g_order)*(1-sum(row))
            secondary.append(('min',choice))
        tie_complete=True
        for direction,expression in secondary:
            if direction=='max':model.maximize(expression)
            else:model.minimize(expression)
            status=run()
            if status in (cp_model.OPTIMAL,cp_model.FEASIBLE):pairs=read_pairs()
            if status!=cp_model.OPTIMAL:
                tie_complete=False;break
            model.add(expression==int(round(solver.objective_value)))
    # Upper bound on active selected terms (not all candidates), used to bound integerization rounding error.
    selected_limit=len(context.areas)+len(context.positions)+len(context.rels)+len(context.edges)
    scores=context.scores(pairs)
    bind_ctx = 'O5' in context.enabled
    artifact=dict(schema='room_matching/1.0',case_id=req['case_id'],method='ortools_cp_sat',frozen=True,
        objective_version=objective_version(context.frame),geometry_version=GEOMETRY_VERSION,
        input_digests=input_digests(
            req,
            gen,
            area_ranges,
            spatial_context=spatial_context if bind_ctx else None,
            validity_config=validity_config if bind_ctx else None,
        ),
        pairs=pairs,
        unmatched_generated=sorted(set(context.valid)-{j for j in pairs.values() if j is not None}),
        objective=dict(metrics=list(metric_objectives),score_sum=math.fsum(scores.values()),metric_scores=scores,
                       integer_scale=SCALE,integer_value=optimum,integer_upper_bound=bound,
                       rounding_error_bound=selected_limit/(2*SCALE),
                       score_sum_optimality_gap_bound=max(0,bound-optimum)/SCALE+selected_limit/SCALE),
        solver=dict(name='OR-Tools CP-SAT',version=ortools.__version__,primary_status=primary_status,
                    optimal_for_integer_objective=primary_status=='OPTIMAL',tie_break_complete=tie_complete,
                    tie_break='O2_O3_O4_O5_then_requirement_semantics_generated_geometry',
                    workers=1,random_seed=0,time_limit_s=time_limit_s,elapsed_s=round(time.monotonic()-started,6)))
    return seal(artifact)


def preprocess(req, gen, area_ranges=None, *, time_limit_s=60.0, spatial_context=None, validity_config=None):
    try: return solve_matching(req,gen,area_ranges,time_limit_s=time_limit_s,spatial_context=spatial_context,validity_config=validity_config)
    except EvaluationError as exc:
        return dict(schema='room_matching/1.0',frozen=False,status=exc.code,error=dict(metric=exc.metric,message=str(exc)))
    except (KeyError,TypeError,ValueError,AttributeError,OverflowError,GEOSException) as exc:
        return dict(schema='room_matching/1.0',frozen=False,status='invalid_input',error=dict(metric=None,message=str(exc)))
