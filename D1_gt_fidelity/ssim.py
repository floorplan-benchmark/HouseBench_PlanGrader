"""Standard local RGB-SSIM with ROI mean as the primary score, full-image mean as diagnostic only, and fixed (1 + s) / 2 normalization."""
import numpy as np
from skimage.metrics import structural_similarity
from scipy.ndimage import maximum_filter
import hashlib
from preprocessing.geometry_rules import require


def roi_from_support(a_mask,b_mask,p):
    """Dilate the union of GT and generated occupancy/boundary masks by half a window to retain extra predictions while excluding shared far background."""
    require(a_mask.shape==b_mask.shape and a_mask.ndim==2 and a_mask.dtype==bool and b_mask.dtype==bool,
            'Both ROI support inputs must be 2D boolean masks of identical shape')
    width=p['ssim']['win_size']
    return maximum_filter(a_mask|b_mask,size=width,mode='constant',cval=0).astype(bool)


def similarity(a,b,p,roi=None):
    require(a.shape==b.shape and a.ndim==3 and a.shape[-1]==3,'SSIM requires two RGB images of identical shape (H, W, 3)')
    require(np.isfinite(a).all() and np.isfinite(b).all() and min(a.min(),b.min())>=0 and max(a.max(),b.max())<=1,'SSIM inputs must be finite RGB values in [0, 1]')
    value,field=structural_similarity(a,b,full=True,**p['ssim'])
    require(np.isfinite(value) and -1-1e-8<=value<=1+1e-8,'SSIM value is non-finite or outside [-1, 1]',code='evaluation_error')
    raw=float(np.clip(value,-1,1))
    if roi is None:
        # Full-image helper path retained for standard SSIM verification; evaluate() always passes a geometric ROI.
        return dict(raw=raw,normalized=(1+raw)/2,status='complete',parameters=p['ssim']),field
    require(isinstance(roi,np.ndarray) and roi.dtype==bool and roi.shape==a.shape[:2],'ROI must be a 2D boolean mask matching the image height and width')
    margin=(p['ssim']['win_size']-1)//2
    eligible=roi.copy();eligible[:margin,:]=False;eligible[-margin:,:]=False;eligible[:,:margin]=False;eligible[:,-margin:]=False
    require(eligible.any(),'No full-window ROI centers available; cannot fall back to shared background for SSIM',code='evaluation_error')
    local=field.mean(axis=-1);score=float(np.mean(local[eligible]))
    require(np.isfinite(score) and -1-1e-8<=score<=1+1e-8,'ROI-SSIM value is non-finite or outside [-1, 1]',code='evaluation_error')
    score=float(np.clip(score,-1,1))
    return dict(raw=score,normalized=(1+score)/2,status='complete',parameters=p['ssim'],
        aggregation=p['ssim_aggregation'],roi_window_count=int(eligible.sum()),
        total_valid_window_count=int((a.shape[0]-2*margin)*(a.shape[1]-2*margin)),
        roi_mask_sha256=hashlib.sha256(roi.tobytes()).hexdigest(),
        diagnostic_full_image_raw=raw,diagnostic_full_image_normalized=(1+raw)/2),field
