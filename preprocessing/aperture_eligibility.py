"""Filter confirmed failed hosts in derived analysis views without modifying frozen openings or dropping valid sub-interfaces."""
from copy import deepcopy
from .frozen import digest


def select(opening, failed_ids):
    failed=set(failed_ids);declared=set(opening.get('room_ids',[]))
    if not declared&failed:return opening,None
    result=deepcopy(opening);aperture=result.get('aperture',{})
    proof=dict(rule='confirmed_failed_host_components/1.0',original_opening_sha256=digest(opening),
               failed_host_ids=sorted(declared&failed),removed_component_ids=[],source_geometry_modified=False)
    def filter_faces(data):
        physical=data.get('physical_faces')
        if physical:
            for side in physical:
                if side['kind']=='rooms':
                    side['room_ids']=[uid for uid in side['room_ids'] if uid not in failed]
                    if not side['room_ids']:return False
            data['faces']=[f for f in data['faces'] if f['room_id'] not in failed]
            return True
        return not any(f['room_id'] in failed for f in data.get('faces',[]))
    contacts=aperture.get('verified_contacts')
    if contacts:
        kept=[]
        for component in contacts['components']:
            if filter_faces(component):kept.append(component)
            else:proof['removed_component_ids'].append(component['id'])
        if not kept:return None,dict(proof,status='blocked')
        contacts['components']=kept;contacts['clear_width_total_m']=sum(c['clear_width_m'] for c in kept)
        result['room_ids']=sorted({f['room_id'] for c in kept for f in c['faces']})
    elif aperture.get('physical_faces'):
        if not filter_faces(aperture):return None,dict(proof,status='blocked')
        result['room_ids']=sorted({f['room_id'] for f in aperture['faces']})
    elif declared<=failed or len(declared)<=(1 if opening.get('role')=='entry' else 2):
        return None,dict(proof,status='blocked')
    else:return opening,None  # Do not treat unresolved multi-host references as confirmed failures.
    return result,dict(proof,status='partial')
