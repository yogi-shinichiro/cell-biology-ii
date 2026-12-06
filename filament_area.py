"""Image-based region extraction around a centerline; outputs are candidates."""
import cv2
import numpy as np


def extract_region(gray,centerline,allowed,polarity='bright',minimum_contrast=3.,radius=20):
    gray=np.asarray(gray,dtype=np.uint8);seed=np.asarray(centerline)>0;allowed=np.asarray(allowed,bool)
    if gray.shape!=seed.shape or gray.shape!=allowed.shape:raise ValueError('Area image/mask dimensions differ')
    empty=np.zeros(gray.shape,bool)
    info={'area_extraction_method':'image_contrast_seeded_region','area_search_radius_px':radius,
          'area_requires_review':True,'area_extraction_status':'no_centerline','area_seed_coverage':0.}
    if not seed.any():return empty,info
    op=cv2.MORPH_BLACKHAT if polarity=='dark' else cv2.MORPH_TOPHAT
    smooth=cv2.GaussianBlur(gray,(3,3),.8)
    contrast=cv2.morphologyEx(smooth,op,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))
    distance=cv2.distanceTransform((~seed).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    # The centerline limits the search; its thickness does not set the area.
    near=(distance<=radius)&allowed
    ring=(distance>radius*.65)&(distance<=radius)&allowed
    noise_pixels=contrast[ring].astype(float)
    noise=1.4826*np.median(np.abs(noise_pixels-np.median(noise_pixels))) if noise_pixels.size else 0.
    threshold=max(float(minimum_contrast),3.*float(noise))
    # Suppress compression speckles before seed-connected region selection.
    foreground=cv2.morphologyEx((contrast>=threshold).astype(np.uint8),cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))).astype(bool)&near
    count,labels=cv2.connectedComponents(foreground.astype(np.uint8),8)
    seed_near=cv2.dilate(seed.astype(np.uint8),np.ones((3,3),np.uint8))>0
    chosen=np.unique(labels[seed_near&foreground]);chosen=chosen[chosen>0]
    result=np.isin(labels,chosen) if len(chosen) else empty.copy()
    support=cv2.dilate(result.astype(np.uint8),np.ones((3,3),np.uint8))>0
    coverage=float(support[seed].mean())
    clipped=bool(np.any(result&(distance>=radius-1)))
    border=bool(np.any(result[0]) or np.any(result[-1]) or np.any(result[:,0]) or np.any(result[:,-1]))
    info.update(area_contrast_threshold=threshold,area_seed_coverage=coverage,
                area_touches_search_limit=clipped,area_touches_image_border=border,
                area_extraction_status='candidate_search_limit' if clipped or border else 'candidate' if coverage>=.65 else 'insufficient_image_signal')
    # No artificial thickening or filling of invisible gaps.
    if coverage<.65:return empty,info
    return result,info
