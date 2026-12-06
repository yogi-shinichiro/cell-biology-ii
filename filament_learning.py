"""Experimental sparse-label U-Net training and tiled prediction (local PyTorch).

Validation videos are held out as whole groups. Metrics apply only to explicitly
labeled pixels, not to complete masks or filament length accuracy.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parent
for path in [ROOT/'tmp/python_deps',ROOT/'tmp/dl_deps']:
    if path.is_dir():sys.path.insert(0,str(path))

import cv2
import numpy as np
try:
    if __name__=='__main__':print('Loading PyTorch runtime...',flush=True)
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:
    raise ImportError('PyTorchがありません。深層学習の準備が完了しているか確認してください。') from exc
from learning_data import group_id,labeled_samples,read_image,split_by_video


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        def block(a,b):
            return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU(),
                                 nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU())
        self.enc1=block(1,8);self.enc2=block(8,16);self.middle=block(16,32)
        self.dec2=block(48,16);self.dec1=block(24,8);self.out=nn.Conv2d(8,2,1)

    def forward(self,x):
        a=self.enc1(x);b=self.enc2(F.max_pool2d(a,2));c=self.middle(F.max_pool2d(b,2))
        d=self.dec2(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        return self.out(self.dec1(torch.cat([F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1)))


def make_patch(image,mask,point,size):
    # Label padding stays unlabeled: the padded region must never become background.
    half=size//2;cy,cx=map(int,point)
    padded=cv2.copyMakeBorder(image,half,half,half,half,cv2.BORDER_REFLECT_101)
    labels=np.pad(mask,half,constant_values=0)
    return padded[cy:cy+size,cx:cx+size],labels[cy:cy+size,cx:cx+size]


def masked_loss(logits,labels):
    target=labels.long()-1  # 0(unlabeled) -> -1, 1(background)->0, 2(filament)->1
    losses=F.cross_entropy(logits,target,ignore_index=-1,reduction='none')
    terms=[losses[target==c].mean() for c in (0,1) if (target==c).any()]
    if not terms:raise ValueError('指定済みの画素がありません。')
    return torch.stack(terms).mean()


@torch.inference_mode()
def predict_probability(model,image,tile=192,batch_size=4,device='cpu'):
    from filament_pixelnet import PixelNet, predict_image
    if isinstance(model, PixelNet):
        return predict_image(model,image)
    if image.ndim==3:image=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    if min(image.shape)<2:raise ValueError('画像が小さすぎます。')
    h,w=image.shape;stride=tile//2
    def origins(length):
        return sorted(set([*range(0,max(1,length-tile+1),stride),max(0,length-tile)]))
    positions=[(y,x) for y in origins(h) for x in origins(w)]
    padded=cv2.copyMakeBorder(image,0,max(0,tile-h),0,max(0,tile-w),cv2.BORDER_REFLECT_101)
    total=np.zeros(padded.shape,np.float32);count=np.zeros_like(total)
    model.eval()
    for start in range(0,len(positions),batch_size):
        locations=positions[start:start+batch_size]
        patches=np.stack([padded[y:y+tile,x:x+tile] for y,x in locations]).astype(np.float32)/255
        logits=model(torch.from_numpy(patches[:,None]).to(device))
        probabilities=logits.softmax(1)[:,1].cpu().numpy()
        for (y,x),p in zip(locations,probabilities):total[y:y+tile,x:x+tile]+=p;count[y:y+tile,x:x+tile]+=1
    return (total/np.maximum(count,1))[:h,:w]


def train_legacy(project,output,epochs=20,steps=25,batch_size=4,patch=128,seed=17):
    if min(epochs,steps,batch_size)<1 or patch<16 or patch%4:raise ValueError('学習条件が不正です。')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    samples=labeled_samples(project);training,validation=split_by_video(samples,seed)
    loaded=[(s,read_image(Path(project)/s['image'],True),mask) for s,mask in training]
    coords={}
    for i,(_,_,mask) in enumerate(loaded):
        for c in (1,2):
            points=np.argwhere(mask==c)
            if len(points):coords[(i,c)]=points
    model=TinyUNet().to(device);optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    history=[]
    for epoch in range(epochs):
        model.train();epoch_loss=0
        for step in range(steps):
            xx=[];yy=[]
            for b in range(batch_size):
                category=1+(b+step)%2
                keys=[key for key in coords if key[1]==category]
                i,c=random.choice(keys);points=coords[(i,c)];point=points[random.randrange(len(points))]
                _,image,mask=loaded[i];x,y=make_patch(image,mask,point,patch)
                k=random.randrange(4);x,y=np.rot90(x,k),np.rot90(y,k)
                if random.random()<0.5:x,y=np.fliplr(x),np.fliplr(y)
                x=np.clip(x.astype(np.float32)/255*random.uniform(.85,1.15)+random.uniform(-.05,.05),0,1)
                xx.append(x.copy());yy.append(y.copy())
            logits=model(torch.from_numpy(np.stack(xx)[:,None]).to(device))
            loss=masked_loss(logits,torch.from_numpy(np.stack(yy)).to(device))
            optimizer.zero_grad();loss.backward();optimizer.step();epoch_loss+=float(loss.detach())
        history.append(epoch_loss/steps)
        print(f'Epoch {epoch+1}/{epochs}: labeled-pixel loss={history[-1]:.5f}',flush=True)
    tp=fp=fn=tn=0
    for sample,mask in validation:
        image=read_image(Path(project)/sample['image'],True)
        predicted=predict_probability(model,image,device=device)>=.5
        tp+=int(np.count_nonzero(predicted&(mask==2)));fn+=int(np.count_nonzero(~predicted&(mask==2)))
        fp+=int(np.count_nonzero(predicted&(mask==1)));tn+=int(np.count_nonzero(~predicted&(mask==1)))
    groups_train=sorted({s['video_group'] for s,_ in training});groups_val=sorted({s['video_group'] for s,_ in validation})
    assert not set(groups_train)&set(groups_val)
    report={'architecture':'tiny_unet_v1','device':device,'seed':seed,'epochs':epochs,'steps_per_epoch':steps,
      'training_video_groups':groups_train,'validation_video_groups':groups_val,
      'training_images':len(training),'validation_images':len(validation),'training_loss':history,
      'dataset':[{'id':sample['id'],'video_group':sample['video_group'],'video':sample['video'],
                  'frame':sample['frame'],'label_sha256':hashlib.sha256(mask.tobytes()).hexdigest(),
                  'split':'train' if sample['video_group'] in groups_train else 'validation'} for sample,mask in samples],
      'validation_labeled_pixels':{'tp':tp,'fp':fp,'fn':fn,'tn':tn,
         'accuracy':(tp+tn)/max(1,tp+tn+fp+fn),'filament_iou':tp/max(1,tp+fp+fn)},
      'validated_for_length':False,'metrics_scope':'explicitly labeled pixels only; not whole masks or length accuracy',
      'labels':'0=unlabeled (ignored), 1=background, 2=filament'}
    batches=Path(project)/'assistant_batches'
    report['assistant_annotation_audits']=[]
    if batches.exists():
        for audit in sorted(batches.glob('*/audit.json')):
            data=json.loads(audit.read_text(encoding='utf-8'))
            if data.get('status')=='applied':report['assistant_annotation_audits'].append(str(audit.resolve()))
    report['annotation_quality_note']='Labels may include assistant visual annotations; label-only validation is not independent expert ground truth.'
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    torch.save({'format_version':1,'architecture':'tiny_unet_v1','state_dict':{k:v.cpu() for k,v in model.state_dict().items()},
                'report':report},output/'model.pt')
    (output/'training_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved experimental model; filament length accuracy has not been validated.',flush=True)
    return report


def load_model(path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data.get('format_version')==2 and data.get('architecture')=='multiscale_pixelnet_v2':
        from filament_pixelnet import PixelNet
        from filament_features import FEATURE_VERSION
        if data.get('feature_version')!=FEATURE_VERSION:raise ValueError('特徴量の版が一致しません。')
        model=PixelNet(data['channels'])
    elif data.get('format_version')==1 and data.get('architecture')=='tiny_unet_v1':
        model=TinyUNet()
    else:
        raise ValueError('対応していない学習モデルです。')
    model.load_state_dict(data['state_dict']);model.eval();torch.set_num_threads(2)
    return model,data['report']


def train(project,output,epochs=30,steps=50,batch_size=4,patch=128,seed=17,architecture='multiscale_pixelnet_v2'):
    if architecture=='tiny_unet_v1':
        return train_legacy(project,output,epochs,steps,batch_size,patch,seed)
    if architecture!='multiscale_pixelnet_v2':raise ValueError('Unknown architecture')
    from filament_pixelnet import train_pixelnet
    return train_pixelnet(project,output,epochs,steps,batch_size,patch,seed)


def cached_model(path):
    file=Path(path).resolve();key=(str(file),file.stat().st_mtime_ns,file.stat().st_size)
    cache=getattr(cached_model,'cache',{})
    if key not in cache:
        model,report=load_model(file);cache.clear();cache[key]=(model,report);cached_model.cache=cache
    return cache[key]


def predict_with_file(path,image):
    model,report=cached_model(path)
    return predict_probability(model,image),report


def predict_in_roi(path,frame,roi):
    """Include the same feature context at ROI borders as during training."""
    model,report=cached_model(path);x,y,w,h=roi
    if report.get('architecture')=='multiscale_pixelnet_v2':
        from filament_features import HALO
        x0=max(0,x-HALO);y0=max(0,y-HALO)
        right=min(frame.shape[1],x+w+HALO);bottom=min(frame.shape[0],y+h+HALO)
        p=predict_probability(model,frame[y0:bottom,x0:right])
        return p[y-y0:y-y0+h,x-x0:x-x0+w],report
    return predict_probability(model,frame[y:y+h,x:x+w]),report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',required=True);p.add_argument('--output',required=True)
    p.add_argument('--epochs',type=int,default=30);p.add_argument('--steps',type=int,default=50)
    p.add_argument('--batch-size',type=int,default=4);p.add_argument('--patch',type=int,default=128)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--architecture',choices=['multiscale_pixelnet_v2','tiny_unet_v1'],default='multiscale_pixelnet_v2');a=p.parse_args()
    try:train(a.project,a.output,a.epochs,a.steps,a.batch_size,a.patch,a.seed,a.architecture)
    except ValueError as exc:p.error(str(exc))
