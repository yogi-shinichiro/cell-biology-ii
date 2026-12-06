"""Sparse-label neural pixel classifier, with calibration separate from testing."""
import copy
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from filament_features import pixel_features, FEATURE_VERSION

ARCHITECTURE = 'multiscale_pixelnet_v2'


class PixelNet(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.register_buffer('feature_mean', torch.zeros(channels))
        self.register_buffer('feature_std', torch.ones(channels))
        self.net = nn.Sequential(nn.Linear(channels,64),nn.ReLU(),nn.Dropout(.1),
            nn.Linear(64,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,2))

    def forward(self,x):
        return self.net(torch.clamp((x-self.feature_mean)/self.feature_std,-10,10))


@torch.inference_mode()
def probabilities(model, vectors, batch=65536):
    model.eval();parts=[]
    for start in range(0,len(vectors),batch):
        x=torch.from_numpy(np.ascontiguousarray(vectors[start:start+batch])).to(next(model.parameters()).device)
        parts.append(model(x).softmax(1)[:,1].cpu().numpy())
    return np.concatenate(parts) if parts else np.empty(0,np.float32)


def predict_image(model,image):
    f=pixel_features(image)
    return probabilities(model,f.reshape(-1,f.shape[-1])).reshape(f.shape[:2])


def metrics(prob,labels,threshold):
    pred=prob>=threshold;positive=labels==1
    tp=int((pred&positive).sum());fp=int((pred&~positive).sum())
    fn=int((~pred&positive).sum());tn=int((~pred&~positive).sum())
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'precision':tp/max(1,tp+fp),
        'recall':tp/max(1,tp+fn),'filament_iou':tp/max(1,tp+fp+fn),
        'accuracy':(tp+tn)/max(1,len(labels))}


def calibration_score(model,calibration):
    # Threshold and epoch selection use calibration videos, never the test videos.
    probs=[(s,probabilities(model,x),y) for s,x,y in calibration]
    best=None
    for threshold in np.linspace(.1,.95,18):
        groups={}
        for s,p,y in probs:
            part=groups.setdefault(s['video_group'],[[],[]]);part[0].append(p);part[1].append(y)
        scores=[metrics(np.concatenate(p),np.concatenate(y),float(threshold)) for p,y in groups.values()]
        # Sparse scribbles can contain only a few positive pixels in one video.
        # Select on pooled labeled-pixel IoU; retain per-video metrics for review.
        pooled=metrics(np.concatenate([p for s,p,y in probs]),np.concatenate([y for s,p,y in probs]),float(threshold))
        score=pooled['filament_iou']
        if best is None or score>best[0]:
            best=(score,float(threshold),scores)
    return best


def train_pixelnet(project,output,epochs=30,steps=50,batch_size=4,patch=128,seed=17):
    from learning_data import labeled_samples,read_image,split_by_video
    project=Path(project);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if epochs<1 or steps<1 or batch_size<1:raise ValueError('Invalid training parameters')
    torch.manual_seed(seed);torch.set_num_threads(2);rng=np.random.default_rng(seed)
    all_samples=labeled_samples(project)
    project_meta=json.loads((project/'project.json').read_text(encoding='utf-8'))
    focus=set(project_meta.get('training_focus_video_groups',[]))
    if focus:
        from learning_data import annotation_summary
        eligible=sorted(row['video_group'] for row in annotation_summary(all_samples) if row['ready'] and row['video_group'] not in focus)
        if len(eligible)<3:raise ValueError('対象動画以外にも、糸と背景を指定した動画が3本以上必要です。')
        random.Random(seed).shuffle(eligible);test_groups=set(eligible[:max(1,round(len(eligible)*.2))])
        test=[p for p in all_samples if p[0]['video_group'] in test_groups]
        development=[p for p in all_samples if p[0]['video_group'] not in test_groups]
    else:
        development,test=split_by_video(all_samples,seed)
    groups=sorted({s['video_group'] for s,m in development})
    candidates=[g for g in groups if g not in focus]
    random.Random(seed+911).shuffle(candidates)
    ncal=max(1,round(len(candidates)*.25));cal_groups=set(candidates[:ncal])
    fit=[(s,m) for s,m in development if s['video_group'] not in cal_groups]
    calibration=[(s,m) for s,m in development if s['video_group'] in cal_groups]
    path_sets=[{str(Path(s['video']).resolve()) for s,m in part} for part in (fit,calibration,test)]
    if any(path_sets[i]&path_sets[j] for i in range(3) for j in range(i+1,3)):
        raise ValueError('同じ動画が別のグループで重複登録されています。分割を確認してください。')
    if len(groups)-ncal<2:raise ValueError('Training requires at least two fitting videos')
    collections={'fit':[],'calibration':[],'test':[]};records=[];snapshot=output/'training_input'
    (snapshot/'labels').mkdir(parents=True,exist_ok=True)
    for split,part in [('fit',fit),('calibration',calibration),('test',test)]:
        for s,mask in part:
            # Snapshot labels before training; later UI edits cannot change this run.
            from learning_data import write_png
            write_png(snapshot/'labels'/f"{s['id']}.png",mask)
            row=dict(s,image=str((project/s['image']).resolve()),label=f"labels/{s['id']}.png")
            records.append(dict(row,split=split,label_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                image_sha256=hashlib.sha256((project/s['image']).read_bytes()).hexdigest()))
            # No test-image features are computed until the final checkpoint is fixed.
            if split=='test':continue
            image=read_image(project/s['image'],True);f=pixel_features(image)
            xs=[];ys=[]
            for c in (1,2):
                y,x=np.nonzero(mask==c)
                if split=='fit' and len(x)>4000:
                    keep=rng.choice(len(x),4000,replace=False);y=y[keep];x=x[keep]
                xs.append(f[y,x]);ys.append(np.full(len(x),c-1,np.int64))
            collections[split].append((s,np.concatenate(xs),np.concatenate(ys)))
            print(f"Prepared {split}: {s['name']} / {s['phase']}",flush=True)
    (snapshot/'project.json').write_text(json.dumps({'version':1,'samples':records},ensure_ascii=False,indent=2),encoding='utf-8')
    datasets=collections['fit'];cal=collections['calibration']
    channels=datasets[0][1].shape[1];model=PixelNet(channels)
    all_x=np.concatenate([x for _,x,_ in datasets]);all_y=np.concatenate([y for _,_,y in datasets])
    if set(all_y)!={0,1} or set(np.concatenate([y for _,_,y in cal]))!={0,1}:
        raise ValueError('Fit and calibration sets must both contain filament and background labels')
    model.feature_mean.copy_(torch.from_numpy(all_x.mean(axis=0)))
    model.feature_std.copy_(torch.from_numpy(np.maximum(all_x.std(axis=0),.01)))
    strata=[]
    for _,x,y in datasets:
        for c in (0,1):
            values=x[y==c]
            if len(values):strata.append((c,values))
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.005)
    history=[];best_score=-1;best_state=None;best_epoch=0;best_threshold=.5
    for epoch in range(epochs):
        model.train();total=0.
        for step in range(steps):
            xs=[];ys=[]
            # Equal weight per image/class, rather than millions of correlated pixels.
            for k in range(max(4,batch_size*2)):
                c=(step+k)%2;choices=[v for category,v in strata if category==c]
                v=choices[int(rng.integers(len(choices)))];v=v[rng.integers(len(v),size=256)]
                xs.append(v);ys.append(np.full(len(v),c,np.int64))
            x=torch.from_numpy(np.concatenate(xs));y=torch.from_numpy(np.concatenate(ys))
            optimizer.zero_grad();loss=F.cross_entropy(model(x),y);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();total+=float(loss.detach())
        score,threshold,_=calibration_score(model,cal)
        history.append({'epoch':epoch+1,'loss':total/steps,'calibration_labeled_iou':score,'threshold':threshold})
        if score>best_score:
            best_score=score;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch+1;best_threshold=threshold
        print(f"Epoch {epoch+1}/{epochs}: loss={total/steps:.4f}, calibration IoU={score:.4f}, threshold={threshold:.2f}",flush=True)
    model.load_state_dict(best_state);model.eval()
    # Locked model and threshold; untouched test videos are evaluated once.
    test_probs=[];test_labels=[];per_image=[]
    from learning_data import write_png
    for s,mask in test:
        image=read_image(project/s['image'],True);prob=predict_image(model,image);sel=mask>0
        p=prob[sel];y=mask[sel].astype(np.int64)-1
        test_probs.append(p);test_labels.append(y)
        per_image.append({'id':s['id'],'name':s['name'],'phase':s['phase'],**metrics(p,y,best_threshold)})
        write_png(output/'validation_masks'/f"{s['id']}.png",(prob>=best_threshold).astype(np.uint8)*255)
        print(f"Tested held-out image: {s['name']} / {s['phase']}",flush=True)
    result=metrics(np.concatenate(test_probs),np.concatenate(test_labels),best_threshold)
    report={'architecture':ARCHITECTURE,'feature_version':FEATURE_VERSION,'feature_channels':channels,'device':'cpu',
        'seed':seed,'epochs':epochs,'steps_per_epoch':steps,'best_epoch':best_epoch,'inference_threshold':best_threshold,
        'training_focus_video_groups':sorted(focus),
        'calibration_labeled_iou':best_score,'calibration_selection':'pooled labeled-pixel IoU; separate videos',
        'training_history':history,
        'training_video_groups':sorted({s['video_group'] for s,m in fit}),
        'calibration_video_groups':sorted(cal_groups),'validation_video_groups':sorted({s['video_group'] for s,m in test}),
        'training_images':len(fit),'calibration_images':len(calibration),'validation_images':len(test),
        'dataset':records,'validation_labeled_pixels':result,'validation_per_image':per_image,
        'validated_for_length':False,'metrics_scope':'explicitly labeled pixels only; not whole masks or length accuracy',
        'labels':'0=unlabeled (ignored), 1=background, 2=filament',
        'annotation_quality_note':'Sparse annotations may include assistant points; test labels are not independent expert dense ground truth.',
        'recommended_for_preview':bool(result['filament_iou']>=.5 and result['precision']>=.7),
        'assistant_annotation_audits':[str(p.resolve()) for p in sorted((project/'assistant_batches').glob('*/audit.json'))
             if json.loads(p.read_text(encoding='utf-8')).get('status')=='applied']}
    torch.save({'format_version':2,'architecture':ARCHITECTURE,'channels':channels,'feature_version':FEATURE_VERSION,
        'state_dict':model.state_dict(),'report':report},output/'model.pt')
    (output/'training_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f"Saved model: held-out IoU={result['filament_iou']:.4f}, precision={result['precision']:.4f}; length accuracy unvalidated.",flush=True)
    return report
