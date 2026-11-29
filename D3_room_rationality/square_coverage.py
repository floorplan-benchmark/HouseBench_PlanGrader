"""Exact union of all contained axis-aligned probe squares, capped by the reference size."""
import numpy as np
from scipy.ndimage import maximum_filter1d
def levels(mask,n):
    rows,cols=mask.shape
    offsets=np.arange(cols,dtype=np.int32);below=np.zeros(cols+1,dtype=np.int32)
    sizes=np.empty((rows,cols),dtype=np.int32)
    for i in range(rows-1,-1,-1):
        cap=np.where(mask[i],np.minimum(np.minimum(below[:-1],below[1:])+1,n),0)
        # Unroll s[j]=min(cap[j],1+s[j+1]) with a vectorized suffix minimum.
        sizes[i]=np.minimum.accumulate((cap+offsets)[::-1])[::-1]-offsets
        below[:-1]=sizes[i]
    best=np.zeros_like(sizes)
    largest=int(sizes.max(initial=0))
    tile=1
    while tile<=largest:
        yy,xx=np.nonzero((sizes>=tile)&(sizes<2*tile))
        if len(yy):
            side=sizes[yy,xx];shift=side-tile
            corners=np.zeros_like(sizes)
            # Four equal dyadic squares anchored at the corners cover the original square exactly.
            for dy,dx in ((0,0),(0,shift),(shift,0),(shift,shift)):
                np.maximum.at(corners,(yy+dy,xx+dx),side)
            if tile>1:
                for axis in (0,1):
                    corners=maximum_filter1d(corners,size=tile,axis=axis,origin=(tile-1)//2,mode='constant',cval=0)
            np.maximum(best,corners,out=best)
        tile*=2
    return best
