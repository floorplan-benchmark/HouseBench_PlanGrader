"""Validate unified aperture net-wall/space interfaces without reading model or ground-truth native files."""
from copy import deepcopy
import math
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import unary_union
from .geometry_rules import require,finite
from .frozen import digest


def unusable_opening_evidence(opening, *, geometry_completeness=None):
    """Accept confirmed failure declarations on complete final geometry without turning missing/unknown data into design failures."""
    data=opening.get('geometry_validity')
    if data is None:return None
    require(isinstance(data,dict) and data.get('schema')=='opening_geometry_validity/1.0',
            'Invalid opening_geometry_validity schema')
    require(data.get('status')=='confirmed_unusable','Unusable opening is not confirmed; cannot score as a missing usable opening',
            code='scoring_precondition_failed')
    require(data.get('geometry_completeness')=='complete' and geometry_completeness=='complete',
            'Unusable opening can only be confirmed on complete final generated geometry',code='scoring_precondition_failed')
    require(data.get('source_geometry_preserved') is True,'Unusable opening must preserve its source geometry')
    require(isinstance(data.get('basis'),str) and data['basis'].strip(),'Unusable opening is missing a non-empty basis')
    reasons=data.get('reasons')
    require(isinstance(reasons,list) and reasons and all(isinstance(reason,str) and reason.strip() for reason in reasons),
            'Unusable opening must list non-empty confirmed failure reasons')
    segment=opening.get('segment')
    require(isinstance(segment,(list,tuple)) and len(segment)==2
            and all(isinstance(point,(list,tuple)) and len(point)==2 and all(finite(x) for x in point) for point in segment),
            'Unusable opening must still retain a finite 2D original axis; missing/non-finite coordinates are not confirmed failures')
    require(opening.get('width_status')=='known' and finite(opening.get('effective_width'))
            and opening['effective_width']>=0,'Unknown opening extent cannot be treated as confirmed unusable',code='scoring_precondition_failed')
    return dict(deepcopy(data),opening_id=opening.get('id'),original_segment=deepcopy(segment),
                opening_kind=opening.get('kind'),opening_role=opening.get('role'),
                declared_room_ids=deepcopy(opening.get('room_ids',[])),
                behavior='retain_original_output_diagnostic_no_passage_or_light_cut')


def _validate_full_aperture(opening, rooms, walls=None):
    data=opening.get('aperture')
    if data is None:return None
    require(data.get('schema')=='wall_aperture/1.0' and data.get('basis'),'Aperture schema or basis is missing')
    cut=shape(data['cut_geometry']);axis=LineString(opening['segment'])
    require(cut.geom_type=='Polygon' and cut.is_valid and cut.area>0,'Through-wall aperture cut_geometry must be a valid non-empty Polygon')
    require(cut.buffer(1e-7).covers(axis),'Aperture cut_geometry does not cover the original opening axis')
    faces=data.get('faces',[])
    physical=data.get('physical_faces')
    if physical is None:
        require(len(faces) in {1,2} and len({f['room_id'] for f in faces})==len(faces),'Aperture room face references are duplicated or missing')
    else:
        require(len(physical)==2,'Aperture must retain exactly two physical_faces')
        expected=[]
        for side in physical:
            line=LineString(side['segment']);kind=side['kind'];ids=side['room_ids']
            require(kind in {'rooms','exterior','unassigned'} and len(ids)==len(set(ids)),'Invalid aperture physical_faces declaration')
            require(cut.buffer(1e-7).covers(line) and abs(line.length-axis.length)<1e-6,'Physical face position or width is inconsistent with aperture')
            if kind=='rooms':
                require(bool(ids),'Room physical face references no host room')
                expected.extend(dict(room_id=rid,segment=side['segment']) for rid in ids)
                # Multiple hosts on the same side are allowed only when their source geometries actually overlap, never to fabricate a passage.
                for i,a in enumerate(ids):
                    for b in ids[i+1:]:require(a in rooms and b in rooms and rooms[a].intersection(rooms[b]).area>1e-7,'Multiple hosts on the same physical side do not geometrically overlap')
            else:
                require(not ids,'Non-room physical face must not reference rooms')
                if kind=='unassigned':
                    space=shape(side['geometry'])
                    require(space.is_valid and space.area>0 and line.difference(space.boundary.buffer(1e-7)).length<1e-7,'Unassigned void geometry is inconsistent with the aperture')
        from collections import Counter
        key=lambda f:(f['room_id'],tuple(tuple(p) for p in f['segment']))
        require(Counter(map(key,expected))==Counter(map(key,faces)),'Mismatch between physical_faces and faces')
        require(LineString(physical[0]['segment']).distance(LineString(physical[1]['segment']))>1e-7,'Opposite physical faces of the aperture coincide')
    require(set(opening.get('room_ids',[]))=={f['room_id'] for f in faces},'Aperture faces do not match opening room_ids')
    face_lines=[]
    for face in faces:
        require(face['room_id'] in rooms,'Aperture references an unknown room')
        line=LineString(face['segment']);poly=rooms[face['room_id']]
        require(poly.is_valid and line.length>0 and line.difference(poly.boundary.buffer(1e-7)).length<1e-7,'Aperture face does not lie on the actual net room boundary')
        require(cut.buffer(1e-7).covers(line) and abs(line.length-axis.length)<1e-6,'Aperture face width or position is inconsistent with the opening')
        face_lines.append(line)
    require(all(cut.intersection(p).area<1e-7 for p in rooms.values() if p.is_valid),'Aperture cut_geometry encroaches into a declared room interior')
    external=data.get('external_face')
    if physical is None:require((len(faces)==1)==bool(external),'Inconsistent interior/exterior aperture face declaration')
    else:
        outside=[s for s in physical if s['kind']=='exterior']
        require(len(outside)<=1 and bool(outside)==bool(external),'Inconsistent exterior physical_faces and external_face declaration')
        if outside:require(outside[0]['segment']==external,'Exterior physical face coordinates do not match external_face')
    if external:
        line=LineString(external);require(cut.buffer(1e-7).covers(line) and abs(line.length-axis.length)<1e-6,'external_face is inconsistent with the aperture')
        if walls is not None and not walls.is_empty:
            require(line.difference(walls.boundary.buffer(1e-7)).length<1e-6,'Aperture does not cut through to the actual exterior wall face; thin residual wall occlusion is disallowed')
    return dict(cut=cut,faces=faces,external_face=external,basis=data['basis'],physical_faces=deepcopy(physical))


def _coordinate_pair(value,label):
    require(isinstance(value,(list,tuple)) and len(value)==2
            and all(isinstance(p,(list,tuple)) and len(p)==2 and all(finite(x) for x in p) for p in value),
            label+' must be a pair of finite 2D endpoints')
    line=LineString(value)
    require(line.is_valid and line.length>0,label+' must have positive length')
    return line


def validate_aperture(opening, rooms, walls=None):
    """Validate a full aperture or all contiguous verified sub-components submitted by the adapter without filling faces or picking the largest component."""
    data=opening.get('aperture')
    if data is None:return None
    require(isinstance(data,dict),'aperture must be a dictionary')
    contacts=data.get('verified_contacts')
    if contacts is None:
        result=_validate_full_aperture(opening,rooms,walls)
        axis=_coordinate_pair(opening['segment'],'Opening axis')
        component=dict(id='full',cut=result['cut'],faces=deepcopy(result['faces']),
            external_face=deepcopy(result['external_face']),axis_segment=deepcopy(opening['segment']),
            clear_width_m=axis.length,interval_m=[0.,axis.length],physical_faces=deepcopy(result.get('physical_faces')))
        return dict(result,components=[component],source_cut=result['cut'],source_axis=axis,
                    clear_width_total_m=axis.length,contact_policy='legacy_complete_faces')
    require(data.get('schema')=='wall_aperture/1.0' and data.get('basis'),'Aperture schema or basis is missing')
    require(isinstance(contacts,dict) and contacts.get('schema')=='aperture_contacts/1.0'
            and isinstance(contacts.get('basis'),str) and contacts['basis'].strip(),'verified_contacts schema or basis is missing')
    require(contacts.get('geometry_tolerance_m')==1e-7,'verified_contacts geometry_tolerance_m must be fixed at 1e-7 m')
    require(contacts.get('source_cut_sha256')==digest(data['cut_geometry'])
            and contacts.get('source_axis_sha256')==digest(opening['segment']),'verified_contacts digest does not match source axis or cut_geometry')
    axis=_coordinate_pair(opening['segment'],'Opening axis');source_cut=shape(data['cut_geometry'])
    require(source_cut.geom_type=='Polygon' and source_cut.is_valid and source_cut.area>0
            and source_cut.buffer(1e-7).covers(axis),'Source cut_geometry is invalid or does not cover the original opening axis')
    rows=contacts.get('components')
    require(isinstance(rows,list) and rows,'No verified pass-through contact components provided; unresolved misaligned contacts cannot be scored as failure',
            code='scoring_precondition_failed')
    start,end=axis.coords[0],axis.coords[-1];length=axis.length
    ux,uy=(end[0]-start[0])/length,(end[1]-start[1])/length
    nx,ny=-uy,ux;radius=max(math.dist(start,p) for p in _polygon_coordinates(source_cut))+length+1.
    components=[];ids=set();intervals=[];hosts=set()
    for row in rows:
        require(isinstance(row,dict),'Contact component must be a dictionary')
        ident=row.get('id');require(isinstance(ident,str) and ident and ident not in ids,'Contact component ID is missing or duplicated');ids.add(ident)
        span=row.get('interval_m');require(isinstance(span,(list,tuple)) and len(span)==2 and all(finite(v) for v in span),
                                         'interval_m must be a pair of finite meter values')
        lo,hi=span;require(-1e-7<=lo<hi<=length+1e-7,'Contact sub-interval lies outside the original opening axis range')
        child_axis=_coordinate_pair(row.get('axis_segment'),'Contact component axis')
        expected=[axis.interpolate(max(0.,lo)),axis.interpolate(min(length,hi))]
        require(math.dist(child_axis.coords[0],expected[0].coords[0])<=1e-7
                and math.dist(child_axis.coords[-1],expected[1].coords[0])<=1e-7,
                'Contact sub-segment must lie along the corresponding interval of the original axis without shifting or rotating the opening')
        width=row.get('clear_width_m')
        require(finite(width) and width>0 and abs(width-(hi-lo))<1e-6
                and abs(width-child_axis.length)<1e-6,'Contact clear_width_m is inconsistent with axis interval length')
        child_cut=shape(row['cut_geometry'])
        require(child_cut.geom_type=='Polygon' and child_cut.is_valid and child_cut.area>0,'Contact sub-aperture cut_geometry must be a valid non-empty Polygon')
        point=lambda t,n:(start[0]+t*ux+n*nx,start[1]+t*uy+n*ny)
        slab=Polygon([point(lo,-radius),point(hi,-radius),point(hi,radius),point(lo,radius)])
        # Where wall depth changes at a sub-interval endpoint, intersecting with a closed slab can leave zero-area
        # line tails from adjacent segments. Tails are not passable area; keep all polygonal parts for verification without expanding the cut.
        expected_cut=unary_union(_polygon_parts(source_cut.intersection(slab)))
        require(child_cut.symmetric_difference(expected_cut).area<=1e-10
                and child_cut.buffer(1e-7).covers(expected_cut) and expected_cut.buffer(1e-7).covers(child_cut),
                'Contact sub-aperture must equal the true intersection of source cut_geometry over that axis interval without reshaping')
        faces=row.get('faces',[]);external=row.get('external_face')
        require(isinstance(faces,list) and (len(faces) in {1,2} or row.get('physical_faces')),'Contact component must have one exterior face or two room faces (or explicit physical_faces)')
        child_hosts=sorted({face['room_id'] for face in faces});hosts.update(child_hosts)
        # Two distinct physical faces may map to the same merged evaluation unit; neither face may be dropped.
        physical=deepcopy(row.get('physical_faces'))
        if physical is None:
            physical=[dict(kind='rooms',room_ids=[face['room_id']],segment=deepcopy(face['segment'])) for face in faces]
            if external:physical.append(dict(kind='exterior',room_ids=[],segment=deepcopy(external)))
        child=dict(opening,segment=deepcopy(row['axis_segment']),effective_width=width,room_ids=child_hosts,
            aperture=dict(schema='wall_aperture/1.0',basis=contacts['basis'],cut_geometry=deepcopy(row['cut_geometry']),
                          faces=deepcopy(faces),external_face=deepcopy(external),physical_faces=physical))
        checked=_validate_full_aperture(child,rooms,walls)
        components.append(dict(id=ident,cut=checked['cut'],faces=deepcopy(checked['faces']),
            external_face=deepcopy(checked['external_face']),axis_segment=deepcopy(row['axis_segment']),
            clear_width_m=float(width),interval_m=[float(lo),float(hi)],physical_faces=deepcopy(physical)))
        intervals.append((lo,hi))
    ordered=sorted(intervals)
    require(all(b[0]>=a[1]-1e-7 for a,b in zip(ordered,ordered[1:])),'Contact component intervals overlap; opening area must not be double-counted')
    for i,a in enumerate(components):
        for b in components[i+1:]:require(a['cut'].intersection(b['cut']).area<=1e-10,'Contact sub-aperture footprints overlap')
    require(hosts==set(opening.get('room_ids',[])),'Combined hosts across contact components do not match declared opening room_ids')
    total=math.fsum(row['clear_width_m'] for row in components)
    require(finite(contacts.get('clear_width_total_m')) and abs(total-contacts['clear_width_total_m'])<1e-6,
            'clear_width_total_m must equal the sum of disjoint verified component widths')
    return dict(cut=unary_union([row['cut'] for row in components]),faces=[face for row in components for face in row['faces']],
        external_face=components[0]['external_face'] if len(components)==1 else None,basis=contacts['basis'],
        components=components,source_cut=source_cut,source_axis=axis,source_faces=deepcopy(data.get('faces',[])),
        clear_width_total_m=total,contact_policy='all_verified_contiguous_source_axis_components',
        verified_contacts_id=digest(contacts))


def _polygon_coordinates(polygon):
    return [*polygon.exterior.coords,*[p for ring in polygon.interiors for p in ring.coords]]


def _polygon_parts(geometry):
    if geometry.geom_type=='Polygon':return [geometry]
    return [polygon for part in getattr(geometry,'geoms',[]) for polygon in _polygon_parts(part)]


def unconnected_drawn_door(opening, rooms, completeness):
    """A single-sided drawing cannot open a passage to a geometrically absent declared host."""
    if (completeness != 'complete' or opening.get('kind') != 'door' or opening.get('role') != 'interior'
            or opening.get('connectivity_status') != 'unverified_other_side'):
        return None
    aperture = opening.get('aperture') or {}
    if aperture.get('verified_contacts') or aperture.get('physical_faces') or len(aperture.get('faces', [])) >= 2:
        return None
    ids = list(dict.fromkeys(opening.get('room_ids', [])))
    if len(ids) != 2 or any(uid not in rooms for uid in ids):
        return None
    original = opening.get('native_geometry')
    cut = aperture.get('cut_geometry')
    if not original or not cut:
        return None
    block, cut = shape(original), shape(cut)
    if any(g.is_empty or not g.is_valid or g.geom_type not in ('Polygon','MultiPolygon') for g in (block, cut)):
        return None
    distances = {}
    for uid in ids:
        room = rooms[uid]
        if room.is_empty or not room.is_valid:
            return None
        distances[uid] = dict(native_block_m=block.distance(room), submitted_cut_m=cut.distance(room))
    absent = [uid for uid, pair in distances.items() if min(pair.values()) > 1e-7]
    if not absent:
        return None
    return dict(opening_id=opening['id'], reason='unverified_second_side_and_declared_room_outside_drawn_door',
                absent_declared_room_ids=absent, room_distances_m=distances, source_geometry_preserved=True,
                passage_edge_created=False)


def offset_drawn_contacts(opening,rooms,walls,tol=1e-7):
    """Recover observed contacts on opposite cut faces, including longitudinally offset contacts."""
    if (opening.get('connectivity_status')!='unverified_other_side' or opening.get('role')!='interior'
            or opening.get('kind')!='door' or len(set(opening.get('room_ids',[])))!=2):
        return None
    ap=opening.get('aperture') or {}
    if ap.get('verified_contacts') or ap.get('physical_faces') or ap.get('faces') or not ap.get('cut_geometry'):
        return None
    hosts=opening['room_ids']
    if not set(hosts)<=set(rooms):return None
    axis=LineString(opening['segment']); cut=shape(ap['cut_geometry'])
    if (axis.length<=tol or cut.geom_type!='Polygon' or not cut.is_valid or not cut.equals(cut.convex_hull)
            or not walls.buffer(tol).covers(cut) or not cut.buffer(tol).covers(axis)):return None
    if any(cut.intersection(p).area>tol*max(1,cut.length) for p in rooms.values()):return None
    start,end=axis.coords[0],axis.coords[-1];ux=(end[0]-start[0])/axis.length;uy=(end[1]-start[1])/axis.length
    sides={uid:{} for uid in hosts}
    from .geometry_rules import segments
    for a,b in segments(cut):
        length=math.dist(a,b)
        if length<=tol or abs((b[0]-a[0])*uy-(b[1]-a[1])*ux)>tol:continue
        side=(a[1]-start[1])*ux-(a[0]-start[0])*uy
        if abs(side)<tol:continue
        for uid in hosts:
            for c,d in segments(rooms[uid]):
                # Only positive, collinear overlaps. A corner touching the face is insufficient.
                offset=lambda p: (p[1]-a[1])*ux-(p[0]-a[0])*uy
                if max(abs(offset(c)),abs(offset(d)))>tol:continue
                proj=lambda p:(p[0]-start[0])*ux+(p[1]-start[1])*uy
                lo=max(min(proj(a),proj(b)),min(proj(c),proj(d)));hi=min(max(proj(a),proj(b)),max(proj(c),proj(d)))
                if hi-lo>2*tol:sides[uid].setdefault(1 if side>0 else -1,[]).append([lo,hi])
    if not any(k in sides[hosts[0]] and -k in sides[hosts[1]] for k in (-1,1)):return None
    return dict(cut=cut,record=dict(opening_id=opening['id'],component_id='observed_offset_cut_faces',
                source_room_ids=list(hosts),face_intervals_m=sides,positive_geometric_connection=True,
                clear_walking_width_assessed=False,source_geometry_preserved=True))
