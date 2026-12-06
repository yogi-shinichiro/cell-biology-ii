"""Local image-template refinement and evidence for manually seeded paths.

Normalized patches assess appearance, independently of annular photometry.
No coordinates or lengths from a reference are accepted without target evidence.
"""
import cv2
import numpy as np


def match_anchors(source,target,original,predicted,roi,source_evidence=None,target_evidence=None):
    x,y,w,h=roi;points=np.asarray(predicted,float).copy();scores=[];energy=[]
    for i,(old,new) in enumerate(zip(np.asarray(original)-[x,y],points-[x,y])):
        radius=9;px,py=np.rint(old).astype(int);qx,qy=np.rint(new).astype(int)
        if not (radius<=px<w-radius and radius<=py<h-radius):
            scores.append(-1.);energy.append(0.);continue
        template=source[py-radius:py+radius+1,px-radius:px+radius+1]
        left=max(0,qx-radius-4);top=max(0,qy-radius-4)
        right=min(w,qx+radius+5);bottom=min(h,qy+radius+5)
        search=target[top:bottom,left:right]
        if search.shape[0]<19 or search.shape[1]<19 or template.std()<2:
            scores.append(-1.);energy.append(0.);continue
        response=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
        yy,xx=np.indices(response.shape)
        objective=response-.002*((xx+left+radius-new[0])**2+(yy+top+radius-new[1])**2)
        iy,ix=np.unravel_index(np.argmax(objective),objective.shape)
        points[i]=[ix+left+radius+x,iy+top+radius+y]
        cut=search[iy:iy+19,ix:ix+19]
        if source_evidence is not None:
            # Flow normalization can amplify a faded image. Validation uses
            # unscaled raw high-pass pixels, retaining real signal amplitude.
            template=source_evidence[py-radius:py+radius+1,px-radius:px+radius+1]
            ex=ix+left;ey=iy+top;cut=target_evidence[ey:ey+19,ex:ex+19]
            score=float(cv2.matchTemplate(cut,template,cv2.TM_CCOEFF_NORMED)[0,0]) if template.std()>=1. else -1.
        else:score=float(response[iy,ix])
        scores.append(score)
        energy.append(float(cut.std()/max(1.,template.std())))
    return points,np.asarray(scores),np.asarray(energy)


def appearance_evidence(scores,energy):
    valid=(scores>=.8)&(energy>=.5)&(energy<=2.)
    return {'reference_patch_fraction':float(valid.mean()),
            'reference_patch_median':float(np.median(scores)),
            'reference_patch_endpoints':float(min(scores[0],scores[-1])),
            'reference_patch_endpoint_energy_min':float(min(energy[0],energy[-1])),
            'reference_patch_endpoint_energy_max':float(max(energy[0],energy[-1]))}
