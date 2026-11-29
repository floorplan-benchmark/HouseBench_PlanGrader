"""Identify a continuous interface supported by an observed wall, including split or slightly rotated sides."""
import math
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely import get_coordinates

TOL=1e-6
MIN_LENGTH=.35
MAX_GAP=.65
COSINE=math.cos(math.radians(5))

def _sides(poly):
    out=[]
    # With this orientation the right normal points out of the floor polygon on both shells and holes.
    p=orient(poly,sign=1)
    for ring in (p.exterior,*p.interiors):
        pts=list(ring.coords)
        out.append([(a,b) for a,b in zip(pts,pts[1:]) if math.dist(a,b)>1e-10])
    return out

def _parts(g):
    if g.is_empty:return
    if g.geom_type=='Polygon':
        yield g
    else:
        for z in getattr(g,'geoms',()):yield from _parts(z)

def supported_interface(first,second,wall,occupied):
    if wall.is_empty or first.distance(second)>MAX_GAP:return None
    target=[]
    for ring in _sides(second):
        for r,s in ring:
            dx,dy=s[0]-r[0],s[1]-r[1];n=math.hypot(dx,dy)
            target.append((r,s,dx/n,dy/n))
    for ring in _sides(first):
        pieces=[];arc=0.
        for p,q in ring:
            length=math.dist(p,q);ux,uy=(q[0]-p[0])/length,(q[1]-p[1])/length
            start=arc;arc+=length
            def point(t,h):return (p[0]+ux*t+uy*h,p[1]+uy*t-ux*h)
            for r,s,vx,vy in target:
                if ux*vx+uy*vy > -COSINE:continue
                a=(r[0]-p[0])*ux+(r[1]-p[1])*uy;b=(s[0]-p[0])*ux+(s[1]-p[1])*uy
                lo=max(0.,b);hi=min(length,a)
                if hi-lo<=TOL:continue
                h=(r[0]-p[0])*uy-(r[1]-p[1])*ux
                slope=(vx*uy-vy*ux)/(vx*ux+vy*uy)
                def depth(t):return h+(t-a)*slope
                if abs(slope)>1e-14:
                    bounds=sorted((a+(TOL-h)/slope,a+(MAX_GAP-h)/slope))
                    lo=max(lo,bounds[0]);hi=min(hi,bounds[1])
                if hi-lo<=TOL or not TOL<=depth((lo+hi)/2)<=MAX_GAP:continue
                def strip(left,right):
                    return Polygon([point(left,0),point(right,0),point(right,depth(right)),point(left,depth(left))])
                band=strip(lo,hi)
                if band.is_empty or not band.is_valid or band.area<=1e-12:continue
                # Project unsupported portions to the wall's longitudinal coordinate.
                # Intersecting unrelated space can never supply a wall witness.
                holes=[]
                obstacles=[] if wall.covers(band) else [band.difference(wall)]
                obstacles.extend(band.intersection(g) for g in occupied if g.intersects(band))
                for geom in obstacles:
                    for poly in _parts(geom):
                        if poly.area<=1e-10:continue
                        xy=get_coordinates(poly);t=(xy[:,0]-p[0])*ux+(xy[:,1]-p[1])*uy
                        holes.append((max(lo,t.min()),min(hi,t.max())))
                cursor=lo
                for left,right in sorted(holes)+[(hi,hi)]:
                    if left-cursor>TOL:
                        lower,upper=cursor,left
                        fragment=strip(lower,upper)
                        if not wall.covers(fragment):
                            lower+=TOL/8;upper-=TOL/8
                            fragment=strip(lower,upper) if upper>lower else Polygon()
                        if upper>lower and not fragment.is_empty and wall.covers(fragment) and all(
                                not g.intersects(fragment) or g.intersection(fragment).area<=1e-10 for g in occupied):
                            pieces.append((start+lower,start+upper,point(lower,depth(lower)),point(upper,depth(upper)),(ux,uy)))
                    cursor=max(cursor,right)
        if not pieces:continue
        # Treat the ring seam like any other vertex. Stitched intervals must be consecutive
        # on BOTH physical faces and progress in the same direction.
        pieces.sort();runs=[]
        for lo,hi,lface,rface,vec in pieces+[(a+arc,b+arc,c,d,e) for a,b,c,d,e in pieces]:
            if hi-lo>=MIN_LENGTH:
                return dict(length_m=hi-lo,basis='continuous_wall_supported_faces')
            merged=[]
            for start,end,tip,prior in runs:
                if lo-end>TOL or lo<end-TOL:continue
                if math.dist(lface,tip)>2*TOL or sum(x*y for x,y in zip(vec,prior))<COSINE:continue
                merged.append(start)
            start=min([lo,*merged])
            if hi-start>=MIN_LENGTH and hi-start<=arc+TOL:
                return dict(length_m=hi-start,basis='continuous_wall_supported_faces')
            runs=[row for row in runs if row[1]>=lo-TOL]
            runs.append((start,hi,rface,vec))
    return None
