"""Copy a teaching project and add confirmed, exact-frame centerline labels.

Original human labels and manual measurements are never overwritten. This is a
new project, so later user edits or a changed trace cannot leave hidden stale
labels in the original. Untraced areas are not assumed to be background.
"""
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np
from learning_data import load_project,read_labels,read_image,write_png,group_id
from manual_traces import load_traces,record_segments,video_identity
from output_naming import make_output_directory


def preferred_project(root):
    root=Path(root);pointer=root/'learning_projects/latest_project.json'
    if pointer.exists():
        path=Path(json.loads(pointer.read_text(encoding='utf-8'))['path'])
        if (path/'project.json').exists():return path
    return root/'learning_data'


def build_project(root,video=None):
    root=Path(root);base=root/'learning_data';data=load_project(base)
    selected=Path(video).resolve() if video else None
    traces=[];skipped=[]
    for file in sorted((root/'manual_corrections').glob('*.json')):
        header=json.loads(file.read_text(encoding='utf-8'));source=Path(header['video']['path'])
        if selected is not None and source.resolve()!=selected:continue
        if not source.exists():skipped.append(str(file));continue
        record=load_traces(file,source)
        record['frames']={k:v for k,v in record['frames'].items() if v.get('source')!='ai_auto_saved'}
        if record['frames']:traces.append((file,source,record))
    if not traces:raise ValueError('この動画の保存済み手動補正がありません。先に数時刻の糸をなぞって保存してください。')
    project=make_output_directory((selected.stem if selected else '全動画')+'_手動補正からの教師データ.pt',root/'learning_projects')
    copied=[]
    for sample in data['samples']:
        s=dict(sample);s['image']=str((base/sample['image']).resolve())
        s['label']=f"labels/{sample['id']}.png";write_png(project/s['label'],read_labels(base,sample));copied.append(s)
    data['samples']=copied;known={(s['video_group'],s['frame']):s for s in copied}
    audit={'source':'confirmed_manual_centerlines','original_project':str(base.resolve()),'status':'applied',
        'rule':'Centerline width 1 pixel; add foreground only where unlabeled; existing background and foreground win.',
        'not_background':'Pixels outside manual lines are left unlabeled unless already explicitly labeled.',
        'skipped_missing_videos':skipped,'frames':[]}
    focus=set()
    for file,source,trace in traces:
        trace_hash=hashlib.sha256(json.dumps(trace,ensure_ascii=False,sort_keys=True).encode('utf-8')).hexdigest()
        group=group_id(source);focus.add(group);cap=cv2.VideoCapture(str(source))
        try:
            fps=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or fps<=0:raise ValueError(f'動画を開けません：{source.name}')
            for key,record in sorted(trace['frames'].items(),key=lambda item:int(item[0])):
                index=int(key)
                if not 0<=index<count:raise ValueError('補正フレームが動画範囲の外です。')
                sample=known.get((group,index))
                if sample is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,image=cap.read()
                    if not ok:raise ValueError(f'フレームを読めません：{source.name} {index}')
                    if round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1!=index:raise ValueError('フレーム位置が一致しません。')
                    h,w=image.shape[:2];sid=f'{group}_{index:08d}'
                    sample={'id':sid,'video_group':group,'video':str(source.resolve()),'name':source.name,
                        'source_identity':video_identity(source),'frame':index,'time_s':index/fps,'phase':'手動補正から',
                        'width':w,'height':h,'image':f'images/{sid}.png','label':f'labels/{sid}.png'}
                    write_png(project/sample['image'],image)
                    write_png(project/sample['label'],np.zeros((h,w),np.uint8))
                    data['samples'].append(sample);known[(group,index)]=sample
                else:
                    image=read_image(project/sample['image']);h,w=image.shape[:2]
                if (record['width'],record['height'])!=(w,h):raise ValueError('補正の解像度が一致しません。')
                lines=record_segments(record,w,h);candidate=np.zeros((h,w),np.uint8)
                for line in lines:cv2.polylines(candidate,[np.rint(line).astype(np.int32)],False,2,1)
                mask=read_labels(project,sample);before=mask.copy();add=(candidate==2)&(mask==0);mask[add]=2
                assert np.array_equal(mask[before!=0],before[before!=0])
                write_png(project/sample['label'],mask)
                audit['frames'].append({'id':sample['id'],'video':str(source.resolve()),'frame':index,
                    'source_trace':str(file.resolve()),'trace_updated_at_utc':record.get('updated_at_utc'),
                    'manual_source':record.get('source','manual_drawn'),'added_foreground_pixels':int(add.sum()),
                    'conflicts_with_existing_background':int(((candidate==2)&(before==1)).sum()),
                    'trace_snapshot_sha256':trace_hash})
                print(f"Imported manual trace: {source.name} / {index/fps:.3f}s",flush=True)
        finally:cap.release()
    data['samples'].sort(key=lambda s:(s['name'],s['frame'],s['id']))
    # The user's target videos must actually be used for fitting, rather than all
    # their new examples accidentally landing in the held-out video split.
    data['training_focus_video_groups']=sorted(focus)
    data['manual_import_note']='Confirmed centerlines are sparse positive examples, not full-object masks. Review green labels before training.'
    (project/'project.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    batch=project/'assistant_batches/manual_trace_import';batch.mkdir(parents=True)
    (batch/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    for old in (base/'assistant_batches').glob('*/audit.json'):
        inherited=json.loads(old.read_text(encoding='utf-8'))
        if inherited.get('status')!='applied':continue
        inherited['inherited_from']=str(old.resolve())
        destination=project/'assistant_batches'/('inherited_'+old.parent.name)
        destination.mkdir(parents=True,exist_ok=True)
        (destination/'audit.json').write_text(json.dumps(inherited,ensure_ascii=False,indent=2),encoding='utf-8')
    pointer=root/'learning_projects/latest_project.json';temp=pointer.with_suffix('.tmp')
    temp.write_text(json.dumps({'path':str(project.resolve())},ensure_ascii=False),encoding='utf-8');temp.replace(pointer)
    return project,{'imported_frames':len(audit['frames']),'images':len(data['samples']),
        'videos':len(focus),'background_conflicts':sum(r['conflicts_with_existing_background'] for r in audit['frames'])}


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--video');a=p.parse_args()
    project,summary=build_project(a.root,a.video)
    print(json.dumps({'project':str(project.resolve()),**summary},ensure_ascii=False),flush=True)
