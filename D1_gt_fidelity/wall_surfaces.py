"""Verify single-room interior stub walls from generic wall surfaces without reading dataset-specific formats."""
from itertools import combinations
import math
from shapely.geometry import LineString,Polygon,mapping
from preprocessing.geometry_rules import geometry,require,finite,segments,visible_intervals


def interior_stubs(rooms,surfaces,*,eps,max_gap,blockers,wall_occupancy=None):
    """Reclaim wall area into a room when both sides of a verified wall face belong to the same room, keeping the original axis line."""
    from .representation import _facing
    require(isinstance(surfaces,list),'wall_surfaces must be a list of generic wall surface objects')
    additions=[];records=[];seen=set()
    for index,row in enumerate(surfaces):
        require(isinstance(row,dict),'Each wall_surfaces entry must be a JSON object')
        surface=geometry(row.get('surface_geometry'))
        axis=geometry(dict(type='LineString',coordinates=[row['start'],row['end']]),'line')
        thickness=row.get('thickness',0)
        require(finite(thickness) and thickness>=0,'Invalid wall surface thickness')
        if not 0<thickness<=max_gap:continue
        for uid,poly in rooms.items():
            if poly.distance(surface)>eps:continue
            for p,u,n,off,lo,hi in _facing(poly,poly,max_gap):
                if abs(abs(off)-thickness)>eps:continue
                r,s=row['start'],row['end'];length=math.dist(r,s)
                if abs(u[0]*(s[1]-r[1])-u[1]*(s[0]-r[0]))>1e-8*length:continue
                lateral=(r[0]-p[0])*n[0]+(r[1]-p[1])*n[1]
                if not min(0,off)-eps<=lateral<=max(0,off)+eps:continue
                a,b=sorted((v[0]-p[0])*u[0]+(v[1]-p[1])*u[1] for v in (r,s))
                a,b=max(lo,a),min(hi,b)
                if b-a<=1e-8:continue
                for low,high in visible_intervals(p,u,n,off,a,b,list(blockers.values())):
                    point=lambda t,d:(p[0]+u[0]*t+n[0]*d,p[1]+u[1]*t+n[1]*d)
                    strip=Polygon([point(low,0),point(high,0),point(high,off),point(low,off)])
                    if not surface.buffer(eps).covers(strip):continue
                    line=LineString([point(low,lateral),point(high,lateral)])
                    key=(uid,line.normalize().wkb)
                    if key in seen:continue
                    seen.add(key);additions.append((uid,strip))
                    records.append(dict(room_id=uid,source_index=index,source_id=row.get('id'),
                        basis='same_room_on_both_sides_of_explicit_wall_surface',
                        geometry=mapping(strip),verified_axis=mapping(line),source_axis=mapping(axis)))
    # Full structural wall occupancy can also verify short stub caps omitted by axis exporters without inferring walls from images or GT outlines.
    if wall_occupancy is not None:
        require(isinstance(wall_occupancy,dict) and wall_occupancy.get('basis'),'wall_occupancy must be an object with a non-empty basis')
        require(isinstance(wall_occupancy.get('geometry'),dict),'wall_occupancy geometry must be an explicit Polygon or MultiPolygon object')
        wall=geometry(wall_occupancy['geometry'],empty=True)
        for uid,poly in rooms.items():
            for p,u,n,off,lo,hi in _facing(poly,poly,max_gap):
                for low,high in visible_intervals(p,u,n,off,lo,hi,list(blockers.values())):
                    if high-low<=1e-8:continue
                    point=lambda t,d:(p[0]+u[0]*t+n[0]*d,p[1]+u[1]*t+n[1]*d)
                    strip=Polygon([point(low,0),point(high,0),point(high,off),point(low,off)])
                    if not wall.buffer(eps).covers(strip):continue
                    line=LineString([point(low,off/2),point(high,off/2)])
                    key=(uid,line.normalize().wkb)
                    if key in seen:continue
                    seen.add(key)
                    extended=LineString([point(low-abs(off)/2,off/2),point(high+abs(off)/2,off/2)]).intersection(wall)
                    additions.append((uid,strip))
                    records.append(dict(room_id=uid,source_index=None,source_id='wall_occupancy',
                        basis='same_room_faces_inside_structural_wall_surface',geometry=mapping(strip),
                        verified_axis=mapping(line),source_axis=mapping(extended)))
    return additions,records
