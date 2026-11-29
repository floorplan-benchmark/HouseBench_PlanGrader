"""Instance-level Panoptic Quality (PQ): per-type one-to-one matching maximizing IoU with IoU > threshold for true positives."""
import math
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from preprocessing.geometry_rules import require


def instances(checked):
    groups=defaultdict(list)
    for uid,r in sorted(checked['units'].items()):
        if not r['shape'].is_empty:groups[r['row']['type']].append((uid,r['shape']))
    return groups


def panoptic_quality(gt,pred,threshold=0.5):
    """Compute per-class PQ = SQ * RQ and macro-average over classes present in GT or generated layouts; uses max-IoU one-to-one assignment because generated rooms may overlap."""
    a,b=instances(gt),instances(pred);rows=[]
    require(a,'GT contains no non-empty room instances',code='invalid_reference')
    for label in sorted(set(a)|set(b)):
        x,y=a.get(label,[]),b.get(label,[]);matches=[]
        if x and y:
            iou=np.zeros((len(x),len(y)))
            for i,(_,p) in enumerate(x):
                for j,(_,q) in enumerate(y):
                    union=p.union(q).area
                    iou[i,j]=p.intersection(q).area/union if union>0 else 0.
            # The PQ denominator is fixed at (|GT| + |pred|) / 2; maximize total IoU over eligible pairs.
            # Pairs at or below threshold receive weight 0 so they cannot displace valid matches.
            eligible=np.where(iou>threshold,iou,0.)
            for i,j in zip(*linear_sum_assignment(-eligible)):
                if iou[i,j]>threshold:matches.append(dict(gt=x[i][0],generated=y[j][0],iou=float(iou[i,j])))
        tp=len(matches);fp=len(y)-tp;fn=len(x)-tp
        denominator=tp+fp/2+fn/2
        sq=math.fsum(m['iou'] for m in matches)/tp if tp else 0.
        rq=tp/denominator if denominator else 0.
        rows.append(dict(type=label,tp=tp,fp=fp,fn=fn,sq=sq,rq=rq,pq=sq*rq,matches=matches))
    return dict(pq=math.fsum(r['pq'] for r in rows)/len(rows),sq=math.fsum(r['sq'] for r in rows)/len(rows),
                rq=math.fsum(r['rq'] for r in rows)/len(rows),iou_threshold=threshold,
                class_average='macro_over_classes_present_in_gt_or_generated',classes=rows)
