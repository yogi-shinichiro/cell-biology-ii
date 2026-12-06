"""Sparse pixel labels: 0=unlabeled, 1=background, 2=filament.

Original image data remain separate from labels. Samples from one source video
share a group so training/validation can be split without adjacent-frame leakage.
"""
import hashlib
import json
import random
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from manual_traces import video_identity


def group_id(video):
    raw=json.dumps(video_identity(video),sort_keys=True,ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()[:24]


def read_image(path,gray=False):
    result=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if result is None:raise ValueError(f'画像を読み込めません：{path}')
    return result


def write_png(path,array):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    ok,buffer=cv2.imencode('.png',array)
    if not ok:raise ValueError('PNGを保存できません。')
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex[:8]+'.tmp');temporary.write_bytes(buffer.tobytes())
    for attempt in range(6):
        try:
            temporary.replace(path);break
        except PermissionError:
            if attempt==5:raise
            time.sleep(.05*2**attempt)


def load_project(root):
    path=Path(root)/'project.json'
    if not path.exists():return {'version':1,'label_values':{'unlabeled':0,'background':1,'filament':2},'samples':[]}
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get('version')!=1:raise ValueError('教師データの形式が一致しません。')
    return data


def prepare_project(videos,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    project=load_project(root);known={s['id'] for s in project['samples']}
    known_frames={(s['video_group'],s['frame']) for s in project['samples']}
    for video in videos:
        video=Path(video).resolve();group=group_id(video)
        cap=cv2.VideoCapture(str(video))
        try:
            fps=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or fps<=0 or count<=0:raise ValueError(f'動画を開けません：{video}')
            for phase,index in [('先頭',0),('中間',count//2),('最後',count-1)]:
                key=f'{group}_{index:08d}'
                if key in known or (group,index) in known_frames:continue
                cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=cap.read()
                if not ok:raise ValueError(f'フレームを読めません：{video} / {index}')
                image=f'images/{key}.png';label=f'labels/{key}.png'
                write_png(root/image,frame)
                if not (root/label).exists():write_png(root/label,np.zeros(frame.shape[:2],np.uint8))
                project['samples'].append({'id':key,'video_group':group,'video':str(video),'name':video.name,
                    'source_identity':video_identity(video),'frame':index,'time_s':index/fps,'phase':phase,
                    'width':frame.shape[1],'height':frame.shape[0],'image':image,'label':label})
                known.add(key)
                known_frames.add((group,index))
        finally:cap.release()
    project['samples'].sort(key=lambda s:(s['name'],s['frame']))
    (root/'project.json').write_text(json.dumps(project,ensure_ascii=False,indent=2),encoding='utf-8')
    return project


def read_labels(root,sample):
    path=Path(root)/sample['label']
    mask=read_image(path,True) if path.exists() else np.zeros((sample['height'],sample['width']),np.uint8)
    if mask.shape!=(sample['height'],sample['width']) or not set(np.unique(mask)).issubset({0,1,2}):
        raise ValueError('教師ラベルの大きさ、または値が不正です。')
    return mask


def labeled_samples(root):
    results=[]
    for sample in load_project(root)['samples']:
        mask=read_labels(root,sample)
        if np.any(mask):results.append((sample,mask))
    return results


def annotation_summary(samples):
    groups={}
    for sample,mask in samples:
        row=groups.setdefault(sample['video_group'],{'video_group':sample['video_group'],'name':sample['name'],
            'filament_pixels':0,'background_pixels':0,'images':0})
        row['filament_pixels']+=int(np.count_nonzero(mask==2))
        row['background_pixels']+=int(np.count_nonzero(mask==1))
        row['images']+=1
    result=sorted(groups.values(),key=lambda r:r['name'])
    for row in result:row['ready']=min(row['filament_pixels'],row['background_pixels'])>=32
    return result


def readiness_message(summary):
    ready=sum(row['ready'] for row in summary)
    lines=[f'糸と背景が両方そろった動画：{ready}本（新しい学習には4本以上必要）',
           '1本の動画につき、どれか1枚以上で両色を保存すれば構いません。',
           '緑だけの指定も残っています。足りない色を追加してください。','']
    for row in summary:
        need=[]
        if row['filament_pixels']<32:need.append('糸（緑）')
        if row['background_pixels']<32:need.append('背景（青）')
        state='両色あり' if not need else '・'.join(need)+'を追加'
        lines.append(f"{row['name']}：{state} ／ 緑 {row['filament_pixels']}、青 {row['background_pixels']}画素")
    if not summary:lines.append('まだ保存された指定がありません。')
    return '\n'.join(lines)


def split_by_video(samples,seed=17):
    summary=annotation_summary(samples)
    # Hold out a video that actually has both classes. Incomplete videos remain
    # useful training examples, but cannot be the sole validation source.
    groups=sorted(row['video_group'] for row in summary if row['ready'])
    if len(groups)<3:
        raise ValueError(readiness_message(summary))
    random.Random(seed).shuffle(groups)
    validation=set(groups[:max(1,round(len(groups)*0.2))])
    train=[p for p in samples if p[0]['video_group'] not in validation]
    valid=[p for p in samples if p[0]['video_group'] in validation]
    for label,part in [('学習',train),('検証',valid)]:
        counts=[sum(int(np.count_nonzero(m==c)) for _,m in part) for c in (1,2)]
        if min(counts)<32:raise ValueError(f'{label}用の糸・背景ラベルが不足しています。各動画で両方を指定してください。')
    return train,valid
