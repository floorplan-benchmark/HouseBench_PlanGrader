"""Semantic IoU: union instances per room type and compute intersection/union areas once for both Macro and Micro IoU."""
import math
from collections import defaultdict
from shapely.geometry import Polygon
from shapely.ops import unary_union
from preprocessing.geometry_rules import require


def semantic_iou(gt,pred):
    def regions(checked):
        groups=defaultdict(list)
        for r in checked['units'].values():
            if not r['shape'].is_empty:groups[r['row']['type']].append(r['shape'])
        return {k:unary_union(v) for k,v in groups.items()}
    a,b=regions(gt),regions(pred);rows=[]
    for label in sorted(set(a)|set(b)):
        x,y=a.get(label,Polygon()),b.get(label,Polygon())
        intersection=x.intersection(y).area;union=x.union(y).area
        if union>0:rows.append(dict(type=label,intersection_area=intersection,union_area=union,iou=intersection/union))
    require(rows,'No valid semantic area present; GT must not be empty',code='invalid_reference')
    numerator=math.fsum(r['intersection_area'] for r in rows);denominator=math.fsum(r['union_area'] for r in rows)
    return dict(macro=math.fsum(r['iou'] for r in rows)/len(rows),micro=numerator/denominator,
                classes=rows,total_intersection=numerator,total_union=denominator)
