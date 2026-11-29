"""Certify that an unresolved source interface lies wholly inside a forbidden centre region."""
import math
from shapely.geometry import LineString,shape,mapping
from shapely.ops import unary_union
from preprocessing.frozen import digest

def blocked_interface(opening,context,wall,radius,tolerance):
    if opening.get('kind')!='open_passage' or opening.get('aperture'):
        return None
    axis=LineString(opening['segment'])
    if not axis.is_valid or axis.length<=0 or wall.is_empty:
        return None
    possible_cuts=[]
    for other in context.get('openings',[]):
        if other.get('kind')=='window':
            continue
        aperture=other.get('aperture') or {}
        if aperture.get('cut_geometry'):
            cut=shape(aperture['cut_geometry'])
            if not cut.is_valid or cut.is_empty:
                return None
            possible_cuts.append(cut.buffer(2*tolerance,join_style=2))
        elif other.get('kind')=='open_passage':
            possible_cuts.append(LineString(other['segment']).buffer(2*tolerance))
        else:
            return None
    retained=wall.difference(unary_union(possible_cuts))
    if retained.is_empty or not retained.is_valid:
        return None
    count=max(1,math.ceil(axis.length/(radius/3)))
    proof=[]
    for i in range(count):
        lo=axis.length*i/count;hi=axis.length*(i+1)/count
        middle=axis.interpolate((lo+hi)/2)
        distance=middle.distance(retained)
        upper=distance+(hi-lo)/2
        if not math.isfinite(upper) or upper>=radius-8*tolerance:
            return None
        proof.append(dict(interval_m=[lo,hi],midpoint=list(middle.coords[0]),distance_to_retained_wall_m=distance,
                          clearance_upper_bound_m=upper))
    return dict(method='distance_to_retained_wall_plus_half_interval_lipschitz_bound',
        agent_radius_m=radius,geometry_tolerance_m=tolerance,source_axis=opening['segment'],
        potential_cuts_include_all_source_doors_and_open_passages=True,source_wall_sha256=digest(mapping(wall)),
        possible_cut_sha256=digest(mapping(unary_union(possible_cuts))),retained_wall_sha256=digest(mapping(retained)),
        intervals=proof,whole_source_interface_has_clearance_below_radius=True,
        drawings_and_room_geometry_unchanged=True)

