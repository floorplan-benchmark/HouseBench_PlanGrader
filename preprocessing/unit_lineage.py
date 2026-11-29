"""Explicit mapping between source rooms, evaluation units, and geometric components; never alters requirement matching."""
from copy import deepcopy
from shapely.geometry import shape
from .frozen import digest
from .geometry_rules import require


def build(units):
    sources={};components={};by_unit={};source_components={}
    for u in units:
        uid=u['id'];require(uid not in by_unit,'Duplicate evaluation unit ID')
        raw=u.get('source_room_ids',[uid]);require(raw and len(raw)==len(set(raw)),'source_room_ids must be non-empty and contain unique IDs')
        for sid in raw:
            require(sid not in sources,'A source room cannot belong to multiple evaluation units')
            sources[sid]=uid
        by_unit[uid]=list(raw);parts=[]
        if u.get('geometry'):
            g=shape(u['geometry'])
            if g.is_valid and not g.is_empty:parts=[g] if g.geom_type=='Polygon' else list(g.geoms)
        components[uid]=[dict(id=f'{uid}:{i}',unit_id=uid,source_room_ids=list(raw))
                         for i,_ in enumerate(parts)]
        originals=u.get('raw_geometry',[])
        for k,sid in enumerate(raw):
            g=shape(originals[k]) if k<len(originals) and originals[k] else None
            source_components[sid]=[c['id'] for c,p in zip(components[uid],parts)
                                   if g is None or not g.is_valid or g.intersection(p).area>0]
        for c in components[uid]:c['source_room_ids']=[sid for sid in raw if c['id'] in source_components[sid]]
    result=dict(schema='unit_lineage/1.0',source_to_unit=sources,unit_to_sources=by_unit,unit_components=components,source_to_components=source_components)
    result['lineage_id']=digest(result)
    return result


def validate(lineage,units):
    require(lineage==build(units),'Unit lineage does not match actual evaluation units')


def source_ids(ids,lineage):
    mapping=lineage['source_to_unit']
    require(all(i in mapping for i in ids),'Unknown source room ID referenced; do not guess evaluation unit IDs')
    return sorted({mapping[i] for i in ids})


def spatial_context(context,lineage):
    """Spatial context defaults to source room IDs; explicit 'unit' namespace targets evaluation unit IDs."""
    if context is None:return None
    result=deepcopy(context);namespace=result.pop('room_id_namespace','source')
    require(namespace in {'source','unit'},'Invalid room_id_namespace in spatial context')
    converted={}
    for sid,row in result.get('rooms',{}).items():
        uid=source_ids([sid],lineage)[0] if namespace=='source' else sid
        require(uid in lineage['unit_to_sources'],'Spatial context references an unknown evaluation unit')
        item=deepcopy(row)
        if item.get('parent_id') is not None:
            item['parent_id']=source_ids([item['parent_id']],lineage)[0] if namespace=='source' else item['parent_id']
            require(item['parent_id']!=uid,'Parent-child spatial relationships cannot be collapsed by unit merging')
        require(uid not in converted or converted[uid]==item,'Conflicting spatial or floor declarations among merged source rooms')
        converted[uid]=item
    result['rooms']=converted
    return result


def resolve_owners(units,lineage):
    for u in units:
        attrs=u.get('attributes',{})
        if attrs.get('owner_source_room_id') is not None:
            owner=source_ids([attrs['owner_source_room_id']],lineage)[0]
            require(attrs.get('owner_id',owner)==owner,'Inconsistent owner_source_room_id and owner_id relationship')
            attrs['owner_id']=owner
        if attrs.get('owner_id') is not None:
            require(attrs['owner_id'] in lineage['unit_to_sources'] and attrs['owner_id']!=u['id'],'owner_id must reference a different evaluation unit')


def circulation_context(context,lineage):
    """Preserve source IDs in the original context and return a converted copy for navigation, including entry openings."""
    result=deepcopy(context)
    from .unresolved_openings import validate_observations, FIELD
    if FIELD in result:
        validate_observations(result[FIELD], lineage['source_to_unit'],
                              known_opening_ids=[o['id'] for o in result.get('openings', [])],
                              geometry_completeness=result.get('geometry_completeness'),
                              opening_resolution_status=result.get('opening_resolution_status'))
        for observation in result[FIELD]:
            observation['source_room_ids'] = list(observation['room_ids'])
            observation['room_ids'] = source_ids(observation['room_ids'], lineage)
    for o in result.get('openings',[]):
        ids=o.get('room_ids',[]);o['source_room_ids']=list(ids)
        o['room_ids']=source_ids(ids,lineage)
        for face in o.get('aperture',{}).get('faces',[]):
            face['room_id']=source_ids([face['room_id']],lineage)[0]
        for side in o.get('aperture',{}).get('physical_faces',[]):
            side['room_ids']=source_ids(side['room_ids'],lineage)
        for component in o.get('aperture',{}).get('verified_contacts',{}).get('components',[]):
            for face in component.get('faces',[]):
                face['room_id']=source_ids([face['room_id']],lineage)[0]
            for side in component.get('physical_faces',[]):
                side['room_ids']=source_ids(side['room_ids'],lineage)
        o['component_candidates']=[c['id'] for uid in o['room_ids'] for c in lineage['unit_components'][uid]]
    p=result.get('geometry_precision',{})
    if 'retained_rounded_room_ids' in p:p['retained_rounded_room_ids']=source_ids(p['retained_rounded_room_ids'],lineage)
    return result
