"""Image-supported automatic detection seeded by confirmed manual traces.

Nearest manual coordinates are guidance, never a length measurement themselves.
Registration, endpoint and signal checks decide whether a candidate may be used.
Every candidate, including rejected ones, is exported separately for inspection.
"""
import json
import math
from pathlib import Path
import cv2
import numpy as np
from manual_traces import record_segments,segments_length,video_identity


def resample(line,spacing=18):
    p=np.asarray(line,float);s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    keep=np.r_[True,np.diff(s)>1e-8];p=p[keep];s=s[keep]
    if len(p)<2:raise ValueError('Reference line has no extent')
    t=np.linspace(0,s[-1],min(80,max(2,int(s[-1]/spacing)+2)))
    return np.column_stack([np.interp(t,s,p[:,0]),np.interp(t,s,p[:,1])])


class ReferenceDetector:
    def __init__(self,args,roi):
        from types import SimpleNamespace
        self.args=SimpleNamespace(video=args.video,polarity=args.polarity,
            learning_model=getattr(args,'learning_model',None),max_move_px=getattr(args,'max_move_px',80.),
            visibility_min_contrast=getattr(args,'visibility_min_contrast',3.),roi_polygon=getattr(args,'roi_polygon',None))
        self.roi=tuple(roi);self.frames=args._manual_data['frames']
        self.cap=cv2.VideoCapture(str(args.video));self.fps=self.cap.get(cv2.CAP_PROP_FPS)
        if not self.cap.isOpened() or not math.isfinite(self.fps) or self.fps<=0:raise ValueError('Reference video cannot be opened')
        self.cache={};self.candidates={}

    def close(self):
        self.cap.release()

    def __del__(self):
        if hasattr(self,'cap'):self.close()

    def _image(self,index):
        if index not in self.cache:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=self.cap.read()
            if not ok:raise ValueError(f'Reference frame {index} unavailable')
            if round(self.cap.get(cv2.CAP_PROP_POS_FRAMES))-1!=index:raise ValueError('Reference seek mismatch')
            if len(self.cache)>=4:self.cache.pop(next(iter(self.cache)))
            self.cache[index]=frame
        return self.cache[index]

    def _flow_image(self,frame):
        from visibility_analysis import VisibilityTracker
        x,y,w,h=self.roi
        gray=cv2.cvtColor(frame[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
        return VisibilityTracker(self.args)._flow_image(gray)

    def _register(self,source,target,points):
        x,y,w,h=self.roi;p=(points-[x,y]).astype(np.float32).reshape(-1,1,2)
        xy=p.reshape(-1,2)
        if np.any(xy<0) or np.any(xy[:,0]>=w) or np.any(xy[:,1]>=h):
            return points.copy(),np.zeros(len(points),bool)
        q,good,_=cv2.calcOpticalFlowPyrLK(source,target,p,None,winSize=(31,31),maxLevel=3,minEigThreshold=1e-5)
        valid=np.zeros(len(points),bool)
        if q is None or good is None:return points.copy(),valid
        q[~np.isfinite(q)]=0
        back,reverse,_=cv2.calcOpticalFlowPyrLK(target,source,q,None,winSize=(31,31),maxLevel=3,minEigThreshold=1e-5)
        if back is None or reverse is None:return points.copy(),valid
        valid=(good.ravel()>0)&(reverse.ravel()>0)
        valid&=np.linalg.norm((back-p).reshape(-1,2),axis=1)<=1.5
        valid&=np.linalg.norm((q-p).reshape(-1,2),axis=1)<=getattr(self.args,'max_move_px',80.)
        positions=q.reshape(-1,2)
        valid&=(positions[:,0]>=0)&(positions[:,0]<w)&(positions[:,1]>=0)&(positions[:,1]<h)
        moved=points.copy()
        if valid.any():
            # Interpolated displacements guide missing interior anchors only.
            # They cannot pass acceptance without independent current-image checks.
            displacement=positions-xy;indices=np.arange(len(points))
            for axis in (0,1):moved[:,axis]+=np.interp(indices,indices[valid],displacement[valid,axis])
        return moved,valid

    def _signal(self,gray,point):
        x,y=np.rint(point).astype(int);h,w=gray.shape
        if not (12<=x<w-12 and 12<=y<h-12):return None
        yy,xx=np.mgrid[-12:13,-12:13];ring=(xx*xx+yy*yy>=36)&(xx*xx+yy*yy<=144)
        background=gray[y-12:y+13,x-12:x+13][ring].astype(float)
        bg=float(np.median(background));noise=max(1.,1.4826*float(np.median(np.abs(background-bg))))
        fg=float(np.median(gray[y-1:y+2,x-1:x+2]));d=(bg-fg) if self.args.polarity=='dark' else (fg-bg)
        return d,d/noise

    def _supported(self,gray,point):
        s=self._signal(gray,point)
        return s is not None and s[0]>=getattr(self.args,'visibility_min_contrast',3.) and s[1]>=2.

    def _continues(self,gray,line):
        for endpoint,inside in [(line[0],line[1]),(line[-1],line[-2])]:
            v=np.asarray(endpoint)-inside;n=np.linalg.norm(v)
            if n and sum(self._supported(gray,np.asarray(endpoint)+v/n*d) for d in range(5,12))>=4:
                return True
        return False

    def _appearance_candidate(self,frame,source_frame,record,source,target):
        """Fresh image paths, with patch evidence rather than a fixed annulus.

        Narrow annuli are contaminated by broad bright ends and reflections.
        Template evidence is an alternative geometric validation, not photometry.
        """
        from appearance_tracking import match_anchors,appearance_evidence
        from guided_trace import draft_path
        from scipy.spatial import cKDTree
        from actomyosin_analyzer import centerline_length
        x,y,w,h=self.roi;lines=[];all_scores=[];all_energy=[];registered=[];ends=[];deviations=[];endpoint_scores=[];endpoint_energy=[]
        gray=cv2.cvtColor(frame[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
        old_gray=cv2.cvtColor(source_frame[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
        raw=gray.astype(np.float32);old_raw=old_gray.astype(np.float32)
        raw-=cv2.GaussianBlur(raw,(31,31),0);old_raw-=cv2.GaussianBlur(old_raw,(31,31),0)
        originals=record_segments(record,record['width'],record['height'])
        mask=np.zeros((h,w),np.uint8)
        for segment in originals:
            original=resample(segment);moved,valid=self._register(source,target,original)
            anchors,scores,energy=match_anchors(source,target,original,moved,self.roi,old_raw,raw)
            # Do not infer filament identity from the learned classifier here.
            # Current local ridge paths must also reproduce the registered shape.
            path,_=draft_path(frame,self.roi,anchors.tolist(),None,self.args.polarity,self.args.roi_polygon)
            local=np.asarray(path)-[x,y]
            if self._continues(old_gray,np.asarray(segment)-[x,y]) or self._continues(gray,local):
                return None
            m=np.zeros((h,w),np.uint8);cv2.polylines(m,[np.rint(local).astype(np.int32)],False,255,1)
            if centerline_length(m,0,{})[2]!='ok':return None
            dense=resample(path,2);guide=resample(anchors.tolist(),2)
            deviations.extend(cKDTree(guide).query(dense)[0].tolist())
            lines.append(path);mask|=m;all_scores.extend(scores);all_energy.extend(energy)
            registered.extend(valid);ends.extend([bool(valid[0]),bool(valid[-1])])
            endpoint_scores.extend([scores[0],scores[-1]]);endpoint_energy.extend([energy[0],energy[-1]])
        evidence=appearance_evidence(np.asarray(all_scores),np.asarray(all_energy))
        evidence.update(reference_patch_endpoints=float(min(endpoint_scores)),
            reference_patch_endpoint_energy_min=float(min(endpoint_energy)),reference_patch_endpoint_energy_max=float(max(endpoint_energy)))
        ratio=segments_length(lines)/segments_length(originals)
        evidence.update(reference_patch_flow_fraction=float(np.mean(registered)),
            reference_patch_path_deviation95=float(np.percentile(deviations,95)),reference_patch_length_ratio=float(ratio))
        good=(all(ends) and evidence['reference_patch_flow_fraction']>=.8
              and evidence['reference_patch_fraction']>=.8 and evidence['reference_patch_median']>=.9
              and evidence['reference_patch_endpoints']>=.85
              and evidence['reference_patch_endpoint_energy_min']>=.5
              and evidence['reference_patch_endpoint_energy_max']<=2.
              and evidence['reference_patch_path_deviation95']<=5. and max(deviations)<=10.
              and .7<=ratio<=1.3)
        if not good:return None
        evidence.update(reference_appearance_verified=True,reference_validation='registered_patch_and_current_ridge')
        return lines,mask,evidence

    def _verify(self,frame,lines,registrations,mask):
        from actomyosin_analyzer import centerline_length
        x,y,w,h=self.roi;gray=cv2.cvtColor(frame[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
        fractions=[];ends=True;continuation=False;support=[];max_gap=0
        for line,registered in zip(lines,registrations):
            fractions.append(float(registered.mean()));ends&=bool(registered[0] and registered[-1])
            local=np.asarray(line)-[x,y];dense=[]
            for a,b in zip(local[:-1],local[1:]):
                n=max(2,int(np.ceil(np.linalg.norm(b-a)))+1)
                dense.extend(np.linspace(a,b,n).tolist())
            flags=[self._supported(gray,p) for p in dense];support.extend(flags);gap=0
            for flag in flags:
                gap=0 if flag else gap+1;max_gap=max(max_gap,gap)
            for endpoint,next_point in [(local[0],local[1]),(local[-1],local[-2])]:
                ends&=self._supported(gray,endpoint)
                v=endpoint-next_point;norm=np.linalg.norm(v)
                if norm<=0:ends=False;continue
                outward=[self._supported(gray,endpoint+v/norm*d) for d in range(5,12)]
                continuation|=sum(outward)>=4
        info={'reference_flow_fraction':min(fractions) if fractions else 0.,
              'reference_endpoint_verified':bool(ends and not continuation),
              'reference_signal_fraction':float(np.mean(support)) if support else 0.,
              'reference_max_weak_gap_samples':int(max_gap)}
        if info['reference_flow_fraction']<.8:reason='registration_uncertain'
        elif not ends or continuation:reason='endpoints_uncertain'
        elif info['reference_signal_fraction']<.85 or max_gap>8:reason='weak_or_missing_signal'
        else:
            # Test every separate line independently. Never bridge separate fibers.
            reason='ok'
            for line in lines:
                m=np.zeros((h,w),np.uint8)
                cv2.polylines(m,[np.rint(np.asarray(line)-[x,y]).astype(np.int32)],False,255,1)
                _,_,topology=centerline_length(m,0,{})
                if topology!='ok':reason='path_topology_uncertain';break
        return reason,info

    def detect(self,frame,index,previous):
        from guided_trace import draft_path
        x,y,w,h=self.roi;mask=np.zeros((h,w),np.uint8)
        nearest=min(map(int,self.frames),key=lambda i:(abs(i-index),i))
        info={'measurement_method':'reference_guided_automatic','reference_frame':nearest,
              'reference_time_s':nearest/self.fps,'reference_detection_accepted':False,
              'reference_uses_learning_model':bool(getattr(self.args,'learning_model',None)),
              'candidate_length_px':np.nan}
        lines=[];registrations=[]
        try:
            record=self.frames[str(nearest)]
            if (record['width'],record['height'])!=(frame.shape[1],frame.shape[0]):raise ValueError('Reference dimensions mismatch')
            source=self._flow_image(self._image(nearest));target=self._flow_image(frame)
            prediction=None
            if getattr(self.args,'learning_model',None):
                from filament_learning import predict_in_roi
                prediction=predict_in_roi(self.args.learning_model,frame,self.roi)
            for segment in record_segments(record,record['width'],record['height']):
                anchors,registered=self._register(source,target,resample(segment))
                path,meta=draft_path(frame,self.roi,anchors.tolist(),getattr(self.args,'learning_model',None),
                    self.args.polarity,getattr(self.args,'roi_polygon',None),prediction=prediction)
                lines.append(path);registrations.append(registered)
                cv2.polylines(mask,[np.rint(np.asarray(path)-[x,y]).astype(np.int32)],False,255,1)
            info['candidate_length_px']=float(segments_length(lines))
            reason,checks=self._verify(frame,lines,registrations,mask);info.update(checks)
            info['reference_appearance_verified']=False
            # Short temporal gaps only. Never extrapolate a stable shape through
            # a long unobserved interval or silently fill invisible endpoints.
            if reason!='ok':
                references=sorted(map(int,self.frames),key=lambda i:(abs(i-index),i))[:3]
                for reference in references:
                    if abs(index-reference)/self.fps>15.:continue
                    other=self.frames[str(reference)]
                    if (other['width'],other['height'])!=(frame.shape[1],frame.shape[0]):continue
                    reference_frame=self._image(reference)
                    reference_flow=source if reference==nearest else self._flow_image(reference_frame)
                    try:
                        alternative=self._appearance_candidate(frame,reference_frame,other,reference_flow,target)
                    except (ValueError,cv2.error):
                        continue
                    if alternative is not None:
                        lines,mask,evidence=alternative;info.update(evidence)
                        info['reference_initial_rejection']=reason
                        info['reference_frame']=reference;info['reference_time_s']=reference/self.fps
                        info['reference_uses_learning_model']=False
                        info['candidate_length_px']=float(segments_length(lines));reason='ok';break
            info['reference_detection_accepted']=reason=='ok'
            status='ok' if reason=='ok' else 'reference_'+reason
        except (ValueError,cv2.error) as exc:
            status='reference_candidate_unavailable';info['reference_error']=str(exc)
            lines=[];mask[:]=0;info['candidate_length_px']=np.nan
        info['detected_segments_json']=json.dumps(lines)
        info['reference_detection_status']=status
        info['near_roi_border']=bool(np.any(mask[:8]) or np.any(mask[-8:]) or np.any(mask[:,:8]) or np.any(mask[:,-8:]))
        self.candidates[str(index)]={'segments':lines,'width':frame.shape[1],'height':frame.shape[0],
            'reference_frame':info['reference_frame'],'reference_time_s':info['reference_time_s'],'detection_status':status,'accepted_automatically':status=='ok',
            'appearance_verified':bool(info.get('reference_appearance_verified',False)),
            'validation':info.get('reference_validation','local_contrast_and_flow'),
            'requires_human_review':status!='ok','candidate_length_px':float(info['candidate_length_px']) if np.isfinite(info['candidate_length_px']) else None}
        length=info['candidate_length_px'] if status=='ok' else np.nan
        center=np.mean(np.asarray([p for line in lines for p in line]),axis=0)-[x,y] if lines else previous
        return length,mask,mask>0,status,center,info

    def save(self,output):
        data={'version':1,'video':video_identity(self.args.video),'kind':'automatic_candidates_not_manual_corrections','frames':self.candidates}
        (Path(output)/'reference_candidates.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

    def finalize_frame(self,index,status):
        record=self.candidates.get(str(index))
        if record:
            record['accepted_automatically']=status=='ok';record['requires_human_review']=status!='ok'
            record['final_status']=status
