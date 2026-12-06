"""Recalculate image area from saved masks without altering prior results."""
import csv,json,hashlib,sys
from pathlib import Path
from types import SimpleNamespace
DEPS=Path(__file__).resolve().parent/'tmp/python_deps'
if DEPS.is_dir():sys.path.insert(0,str(DEPS))
import cv2
import numpy as np
import area_density
from output_naming import result_file,make_output_directory,finalize_result_names
cv2.setNumThreads(2)


def input_signature(source):
    source=Path(source);digest=hashlib.sha256()
    for p in [Path(__file__),Path(area_density.__file__),Path(__file__).with_name('filament_area.py'),source/'settings.json',result_file(source,'actomyosin_results.csv'),*sorted((source/'checks').glob('mask_*.png'))]:
        digest.update(p.name.encode('utf-8'));digest.update(p.read_bytes())
    settings=json.loads((source/'settings.json').read_text(encoding='utf-8'));video=Path(settings['video']);stat=video.stat()
    digest.update(str((stat.st_size,stat.st_mtime_ns)).encode())
    annotation=settings['parameters'].get('area_annotations')
    if annotation:digest.update(Path(annotation).read_bytes())
    return digest.hexdigest()


def analyze(source,reuse=False):
    source=Path(source);settings=json.loads((source/'settings.json').read_text(encoding='utf-8'));p=settings['parameters']
    signature=input_signature(source)
    if reuse:
        for candidate in sorted(source.parent.glob(source.name+'_面積解析*'),reverse=True):
            marker=candidate/'source_result.json'
            if marker.exists():
                saved=json.loads(marker.read_text(encoding='utf-8'))
                if saved.get('source_signature')==signature and result_file(candidate,'area_density_results.csv').exists():
                    print('REUSED '+str(candidate.resolve()),flush=True);return candidate
    video=Path(settings['video']);cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError(f'Cannot open video: {video}')
    out=make_output_directory(source.name+'_面積解析',source.parent);checks=out/'checks';checks.mkdir()
    args=SimpleNamespace(polarity=p.get('polarity','bright'),visibility_min_contrast=p.get('visibility_min_contrast',3),roi_polygon=p.get('roi_polygon'),units_per_pixel=p.get('units_per_pixel'),unit=p.get('unit','mm'),_area_data=area_density.load_annotations(p.get('area_annotations'),video))
    roi=p['roi'];x,y,w,h=roi;fps=settings['fps'];rows=[]
    with result_file(source,'actomyosin_results.csv').open(encoding='utf-8-sig',newline='') as f:records={int(r['frame']):r for r in csv.DictReader(f)}
    try:
        for path in sorted((source/'checks').glob('mask_*.png')):
            index=int(path.stem.split('_')[-1]);r=records.get(index)
            if not r:continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=cap.read()
            if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1!=index:raise ValueError(f'Frame unavailable: {index}')
            mask=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),0)
            # v2 predates manual/learned paths and only saved segmentation masks.
            method=r.get('measurement_method') or ('automatic' if settings.get('analyzer_version')=='2.0' else 'unknown')
            row,area,bg,fixed=area_density.measure(frame,roi,args,index,mask,r['status'],method)
            row.update(frame=index,video_time_s=index/fps,time_from_atp_s=index/fps-p['atp_sec']);rows.append(row)
            for name,image in [('area_mask',area[y:y+h,x:x+w].astype(np.uint8)*255),('area_overlay',area_density.overlay(frame,area,bg,fixed,row['area_source'])[y:y+h,x:x+w])]:
                cv2.imencode('.png',image)[1].tofile(str(checks/f'{name}_{index:07d}.png'))
            if len(rows)%100==0:print(f'{len(rows)} frames',flush=True)
    finally:cap.release()
    area_density.export(rows,out,round(p['baseline_sec']*fps))
    finalize_result_names(out,out.name)
    (out/'source_result.json').write_text(json.dumps({'source':str(source.resolve()),'source_signature':signature,'video':str(video),'method':'image_contrast_seeded_region','requires_review':True,'original_results_unchanged':True},ensure_ascii=False,indent=2),encoding='utf-8')
    print(out.resolve(),flush=True)
    for r in rows:
        if r['frame']==900:print(json.dumps(r,ensure_ascii=False),flush=True)
    return out


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('source');parser.add_argument('--reuse',action='store_true');a=parser.parse_args();analyze(a.source,a.reuse)
