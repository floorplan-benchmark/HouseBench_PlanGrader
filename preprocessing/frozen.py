"""Cross-dimension frozen room-matching contract; never imports or invokes any solver."""
from collections import Counter
import hashlib
import json
from types import SimpleNamespace

from .geometry_rules import require, geometry, GEOMETRY_VERSION
from .contracts import indexed


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def input_digests(req, gen, area_ranges, *, spatial_context=None, validity_config=None):
    out = dict(requirements=digest(req), generated=digest(gen), area_ranges=digest(area_ranges))
    if spatial_context is not None:
        out['spatial_context'] = digest(spatial_context)
    if validity_config is not None:
        out['validity_config'] = digest(validity_config)
    return out


def mapping_identity(artifact):
    keys=['schema','case_id','method','objective_version','geometry_version','input_digests','pairs']
    return digest({k:artifact[k] for k in keys})


def seal(artifact):
    artifact['matching_id'] = mapping_identity(artifact)
    artifact['artifact_sha256'] = digest(artifact)
    return artifact


def validate_frozen(
    artifact,
    req,
    gen,
    area_ranges=None,
    context=None,
    *,
    spatial_context=None,
    validity_config=None,
    check_context_digests=False,
):
    require(isinstance(req,dict) and isinstance(gen,dict), 'Requirements and generated payloads must be JSON objects')
    require('rooms' in gen,'Unified input must explicitly provide rooms',code='needs_data')
    if context is None:
        # Other dimensions only verify identity and input bindings without computing D2 criteria or importing CP-SAT.
        rooms=indexed(req.get('rooms',[]),'requirement rooms')
        generated=indexed(gen.get('rooms',[]),'generated rooms')
        valid={}
        for j,r in generated.items():
            require('geometry' in r,'Generated room is missing the geometry field')
            if not geometry(r['geometry'],empty=True,allow_self_intersection=True).is_empty:valid[j]=r
        context=SimpleNamespace(rooms=rooms,valid=valid,
            candidates={i:[j for j,r in valid.items() if r['type']==q['type']] for i,q in rooms.items()})
    require(isinstance(artifact,dict) and artifact.get('schema')=='room_matching/1.0',
            'Missing preprocessed room_matching/1.0 artifact; evaluation dimensions do not perform room matching', code='needs_preprocessing')
    # v3 uses net-room geometry; v4_centerline is only for requirements declaring wall_centerline frame, and the two are not interchangeable.
    frame=req.get('room_geometry_frame','net_room')
    expected='d1_o2_o5_sum_integer_v4_centerline' if frame=='wall_centerline' else 'd1_o2_o5_sum_integer_v3'
    current=artifact.get('objective_version')==expected and artifact.get('geometry_version')==GEOMETRY_VERSION
    require(artifact.get('frozen') is True and artifact.get('method')=='ortools_cp_sat'
            and current, 'Matching is not frozen or uses an unsupported rule version; create a new matching version explicitly')
    require(artifact.get('case_id')==req['case_id'], 'Matching case_id does not match requirements')
    recorded_digests = artifact.get('input_digests')
    if check_context_digests or spatial_context is not None or validity_config is not None:
        expected_digests = input_digests(
            req,
            gen,
            area_ranges,
            spatial_context=spatial_context,
            validity_config=validity_config,
        )
        require(
            recorded_digests == expected_digests,
            'Bound requirements, generated layout, area_ranges, or spatial validity inputs have changed; re-run preprocessing as a new version',
        )
    else:
        core_expected = input_digests(req, gen, area_ranges)
        require(
            isinstance(recorded_digests, dict)
            and all(recorded_digests.get(k) == v for k, v in core_expected.items()),
            'Bound requirements, generated layout, or area_ranges have changed; re-run preprocessing as a new version',
        )
    require(artifact.get('artifact_sha256')==digest({k:v for k,v in artifact.items() if k!='artifact_sha256'}), 'Frozen matching file digest mismatch; the file has been modified')
    require(artifact.get('matching_id')==mapping_identity(artifact), 'matching_id does not match the frozen correspondence')
    require(artifact.get('solver',{}).get('primary_status') in {'OPTIMAL','FEASIBLE'}, 'Matching has no usable solver status')
    pairs=artifact.get('pairs')
    require(isinstance(pairs,dict) and set(pairs)==set(context.rooms), 'Frozen matching must include every required room ID, using null for unmatched rooms')
    require(all(j is None or isinstance(j,str) and j in context.candidates[i] for i,j in pairs.items()), 'Frozen matching references a missing, empty, or type-mismatched generated room')
    values=[j for j in pairs.values() if j is not None]
    require(len(values)==len(set(values)), 'Frozen matching must not assign the same generated room more than once')
    requested=Counter(r['type'] for r in context.rooms.values())
    generated=Counter(r['type'] for r in context.valid.values())
    counts=Counter(context.rooms[i]['type'] for i,j in pairs.items() if j is not None)
    require(all(counts[t]==min(n,generated[t]) for t,n in requested.items()), 'Frozen matching does not satisfy the maximum matchable count per room type')
    require(artifact.get('unmatched_generated')==sorted(set(context.valid)-set(values)), 'Recorded unmatched_generated list is inconsistent with pairs')
    return dict(pairs)
