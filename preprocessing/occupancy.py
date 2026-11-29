"""Fixed occupancy interpretation from raw boundaries; used as conflict evidence (or D1 similarity under explicit protocol) without overwriting original quality geometry."""
from shapely.geometry import LineString,Polygon,mapping
from shapely.ops import unary_union,polygonize
from .geometry_rules import require,geometry

RULE='ring_even_odd_shell_minus_holes_component_union/1.0'


def odd_inside(point,ring):
    """Half-open horizontal ray even-odd rule, preserving repeated boundary winding counts."""
    x,y=point.x,point.y;odd=False
    for a,b in zip(ring,ring[1:]):
        ax,ay=a;bx,by=b
        if (ay>y)!=(by>y) and x<ax+(y-ay)*(bx-ax)/(by-ay):odd=not odd
    return odd


def from_raw(raw_geometries,obstacles=()):
    """Fill each polygon via exterior even-odd parity minus interior holes, then union all parts without largest-part selection."""
    components=[];lines=[]
    for raw in raw_geometries:
        poly=geometry(raw,empty=True,allow_self_intersection=True)
        for part in getattr(poly,'geoms',[poly]):
            if part.is_empty:continue
            rings=[list(r.coords) for r in [part.exterior,*part.interiors]]
            components.append(rings)
            lines.extend(LineString(r) for r in rings)
    require(components,'Self-intersecting room lacks raw boundary segments to construct occupancy evidence',code='scoring_precondition_failed')
    # unary_union only splits and nodes boundary segments; classification still uses original rings to preserve winding parity.
    faces=list(polygonize(unary_union(lines)));selected=[]
    for face in faces:
        point=face.representative_point()
        if any(odd_inside(point,rings[0]) and not any(odd_inside(point,h) for h in rings[1:]) for rings in components):
            selected.append(face)
    occupied=unary_union(selected) if selected else Polygon()
    if obstacles:
        occupied=occupied.difference(unary_union([geometry(r['geometry']) for r in obstacles]))
    require(occupied.is_valid,'Occupancy evidence constructed under the fixed fill rule is invalid',code='computation_failed')
    return occupied,dict(rule=RULE,source='original_noded_boundary_faces',purpose='conflict_detection_only',
        replaces_original_geometry=False,closed_face_count=len(faces),selected_face_count=len(selected),
        geometry=mapping(occupied),area=occupied.area)
