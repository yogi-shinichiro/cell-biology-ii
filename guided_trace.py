"""Image-guided drafts through user waypoints. Never an accepted measurement.

Paths may be wrong or bridge weak signal. Only the manual editor can save one,
after the user inspects it. This module never writes correction files.
"""
import hashlib
from pathlib import Path
import cv2
import numpy as np


def draft_path(frame, roi, waypoints, learning_model=None, polarity='bright', polygon=None,prediction=None):
    from skimage.graph import route_through_array
    from manual_traces import validated_points
    from roi_geometry import polygon_mask
    points=validated_points(waypoints,frame.shape[1],frame.shape[0])
    x,y,w,h=roi
    local=np.array(points)-[x,y]
    anchors=np.rint(local).astype(int)
    allowed=polygon_mask(roi,polygon)>0 if polygon else np.ones((h,w),bool)
    for px,py in anchors:
        if not (0<=px<w and 0<=py<h and allowed[py,px]):
            raise ValueError('案内点を測定範囲の内側に置いてください。')
    crop=frame[y:y+h,x:x+w]
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    op=cv2.MORPH_BLACKHAT if polarity=='dark' else cv2.MORPH_TOPHAT
    enhanced=cv2.morphologyEx(gray,op,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31))).astype(np.float32)
    scale=max(3.,float(np.percentile(enhanced[allowed],99.5)))
    ridge=np.clip(enhanced/scale,0,1)
    if learning_model:
        from filament_learning import predict_in_roi
        probability,report=prediction if prediction is not None else predict_in_roi(learning_model,frame,roi)
        score=.75*probability+.25*ridge
        threshold=float(report.get('inference_threshold',.5))
    else:
        probability=ridge;score=ridge;threshold=.5
    full=[]
    for first,last in zip(anchors[:-1],anchors[1:]):
        if np.array_equal(first,last):continue
        left=max(0,min(first[0],last[0])-41);top=max(0,min(first[1],last[1])-41)
        right=min(w,max(first[0],last[0])+42);bottom=min(h,max(first[1],last[1])+42)
        offset=np.array([left,top]);a=first-offset;b=last-offset
        guide=np.ones((bottom-top,right-left),np.uint8)
        cv2.line(guide,tuple(a),tuple(b),0,1)
        distance=cv2.distanceTransform(guide,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        # A local corridor avoids remote rims without pretending to infer unseen
        # large bends. More waypoints are required for large curves.
        valid=allowed[top:bottom,left:right]&(distance<=40)
        cost=1.+20.*(1.-score[top:bottom,left:right])**2+.08*distance
        cost[~valid]=np.inf
        try:
            path,total=route_through_array(cost,(int(a[1]),int(a[0])),
                (int(b[1]),int(b[0])),fully_connected=True,geometric=True)
        except ValueError as exc:
            raise ValueError('案内点の間を範囲内で結べません。曲がりに沿って案内点を追加してください。') from exc
        if not np.isfinite(total):
            raise ValueError('案内点の間を範囲内で結べません。')
        path=[(int(px+left),int(py+top)) for py,px in path]
        full.extend(path if not full else path[1:])
    if len(full)<2:raise ValueError('離れた位置に2点以上指定してください。')
    raw=np.array(full,dtype=np.int32)
    # Simplify each subpath only after the route is computed. Keep user waypoints
    # explicitly, so editing guides does not silently move their endpoints.
    simplified=[]
    cursor=0
    for anchor in anchors[1:]:
        matches=np.flatnonzero(np.all(raw[cursor:]==anchor,axis=1))
        if not len(matches):continue
        end=cursor+int(matches[0]);part=raw[cursor:end+1]
        if len(part)>1:
            approx=cv2.approxPolyDP(part.reshape(-1,1,2),.75,False).reshape(-1,2)
            simplified.extend(approx.tolist() if not simplified else approx[1:].tolist())
        cursor=end
    if len(simplified)<2:simplified=[list(full[0]),list(full[-1])]
    drawn=np.zeros((h,w),np.uint8)
    cv2.polylines(drawn,[np.array(simplified,np.int32)],False,1,1)
    if np.any((drawn>0)&~allowed):simplified=raw.tolist()
    result=(np.array(simplified,dtype=float)+[x,y]).tolist()
    result[0]=list(points[0]);result[-1]=list(points[-1])
    p=probability[raw[:,1],raw[:,0]]
    metadata={'algorithm':'waypoint_image_path_v1','waypoints':points,
        'search_corridor_px':40,'median_model_score':float(np.median(p)),
        'model_supported_fraction':float(np.mean(p>=threshold)),
        'model':str(Path(learning_model).resolve()) if learning_model else None,
        'requires_human_review':True,'accepted_automatically':False}
    if learning_model:metadata['model_sha256']=hashlib.sha256(Path(learning_model).read_bytes()).hexdigest()
    return result,metadata
