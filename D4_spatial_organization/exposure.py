"""Endpoint-angle visibility polygon and uniform public-space area integration for bedroom visual exposure."""
import math
import numpy as np
import shapely
from shapely.geometry import Polygon,Point,LineString,mapping
from shapely.ops import unary_union
from scipy.stats import qmc
from preprocessing.opening_topology import lines,polygons
from preprocessing.geometry_rules import require


def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]


class Visibility:
    """Node all occlusion segments; between consecutive endpoint angles, the nearest blocking segment is constant.

    Midpoint rays select the active blocking edge and left/right limit rays intersect it to build the
    exact visibility polygon without fixed-step angular sweeping. Floating-point cleanup only handles
    zero-area degeneracies in the derived visibility polygon and never modifies the source floor plan.
    """
    def __init__(self,floor,barriers):
        self.floor=floor
        network=unary_union([floor.boundary,barriers])
        seg=[]
        for line in lines(network):
            xy=list(line.coords)
            seg.extend((a,b) for a,b in zip(xy,xy[1:]) if math.dist(a,b)>1e-12)
        require(seg,'No visibility domain boundary segments available',code='evaluation_error')
        self.a=np.array([s[0] for s in seg]);self.b=np.array([s[1] for s in seg]);self.s=self.b-self.a
        self.vertices=np.unique(np.vstack([self.a,self.b]),axis=0)

    def polygon(self,point):
        p=np.asarray(point,float);v=self.vertices-p
        angles=np.sort(np.unique(np.mod(np.arctan2(v[:,1],v[:,0]),2*np.pi)))
        lo=angles;hi=np.r_[angles[1:],angles[0]+2*np.pi];keep=hi-lo>1e-13;lo,hi=lo[keep],hi[keep]
        mid=(lo+hi)/2;dirs=np.c_[np.cos(mid),np.sin(mid)];offset=self.a-p
        winner=[]
        for start in range(0,len(dirs),128):
            rays=dirs[start:start+128,None,:];den=cross(rays,self.s[None,:,:])
            with np.errstate(divide='ignore',invalid='ignore'):
                t=cross(offset,self.s)[None,:]/den
                u=cross(offset[None,:,:],rays)/den
            good=(np.abs(den)>1e-14)&(t>1e-10)&(u>=-1e-12)&(u<=1+1e-12)
            distances=np.where(good,t,np.inf);idx=np.argmin(distances,axis=1)
            require(np.isfinite(distances[np.arange(len(idx)),idx]).all(),'Visibility domain contains an unenclosed ray',code='evaluation_error')
            winner.extend(idx.tolist())
        winner=np.asarray(winner);a=self.a[winner];s=self.s[winner]
        boundary=[]
        for theta in [lo,hi]:
            d=np.c_[np.cos(theta),np.sin(theta)];den=cross(d,s)
            require(np.all(np.abs(den)>1e-14),'Degenerate visibility endpoint ray',code='evaluation_error')
            t=cross(a-p,s)/den;boundary.append(p+d*t[:,None])
        ring=np.stack(boundary,axis=1).reshape(-1,2)
        raw=Polygon(ring)
        visible=raw if raw.is_valid else unary_union(polygons(shapely.make_valid(raw)))
        require(not visible.is_empty and visible.is_valid,'Visibility polygon reconstruction failed',code='evaluation_error')
        require(abs(visible.area-abs(raw.area))<=max(1e-9,self.floor.area*1e-10),'Visibility polygon cleanup altered positive area',code='evaluation_error')
        outside=visible.difference(self.floor).area
        require(outside<=max(1e-8,self.floor.area*1e-10),'Visibility polygon extended outside the free floor domain',code='evaluation_error')
        return visible.intersection(self.floor)


def triangles(poly):
    parts=polygons(shapely.constrained_delaunay_triangles(poly))
    parts=sorted(parts,key=lambda p:(p.centroid.x,p.centroid.y,p.area))
    require(parts and abs(sum(p.area for p in parts)-poly.area)<=max(1e-9,poly.area*1e-10),
            'Public observation domain triangulation did not preserve total area',code='evaluation_error')
    return np.array([list(p.exterior.coords)[:3] for p in parts]),np.array([p.area for p in parts])


def sample_points(poly,exponent,seed):
    mesh,areas=triangles(poly);cdf=np.cumsum(areas)/areas.sum()
    values=qmc.Sobol(3,scramble=True,seed=seed).random_base2(exponent)
    idx=np.minimum(np.searchsorted(cdf,values[:,0],side='right'),len(mesh)-1)
    a,b,c=mesh[idx,0],mesh[idx,1],mesh[idx,2];t=np.sqrt(values[:,1])[:,None];u=values[:,2,None]
    return (1-t)*a+t*(1-u)*b+t*u*c


def integrate(public,bedrooms,engine,cfg):
    """Uniform area integration using a fixed nested Sobol sequence; completes after two successive stability checks."""
    points=sample_points(public,cfg['max_sample_exponent'],cfg['sampling_seed'])
    ids=sorted(bedrooms);geoms=[bedrooms[i] for i in ids];areas=np.array([g.area for g in geoms])
    fractions=[];history=[];last=None;stable=0
    for exponent in range(cfg['initial_sample_exponent'],cfg['max_sample_exponent']+1):
        n=2**exponent
        for p in points[len(fractions):n]:
            visible=engine.polygon(p)
            values=np.array([visible.intersection(g).area for g in geoms])/areas
            fractions.append(np.clip(values,0.,1.))
        means=np.asarray(fractions).mean(axis=0)
        delta=None if last is None else float(np.max(np.abs(means-last)))
        stable=stable+1 if delta is not None and delta<=cfg['integration_tolerance'] else 0
        history.append(dict(observer_count=n,mean_exposure=means.tolist(),max_room_change=delta))
        if stable>=2:
            return dict(exposure=dict(zip(ids,means.tolist())),history=history,
                integration_status='two_successive_nested_checks_passed',sample_count=n,
                error_statement='successive_difference_diagnostic_not_a_rigorous_error_bound',
                public_area_m2=public.area,observer_points=points[:n].tolist(),
                bedroom_ids=ids,observer_exposure_fractions=np.asarray(fractions).tolist())
        last=means
    require(False,'Visual exposure area integration did not stabilize within the sample budget',code='evaluation_error')
