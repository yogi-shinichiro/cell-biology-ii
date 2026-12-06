"""Count the saved binary mask itself, including one-pixel centerline masks."""
import csv
import json
from pathlib import Path
import cv2
import numpy as np


def mask_metrics(mask, method=None, units_per_pixel=None):
    if mask is None:
        return {'mask_white_pixel_count':None,'mask_white_area_px2':None,'mask_kind':'not_available'}
    count=int(np.count_nonzero(np.asarray(mask)>0))
    kind='centerline' if method in {'manual_polyline','reference_guided_automatic'} else 'not_requested' if method=='not_requested' else 'segmentation' if method in {'automatic','deep_learning'} else 'unknown'
    result={'mask_white_pixel_count':count,'mask_white_area_px2':count,'mask_kind':kind}
    if units_per_pixel:result['mask_white_area_calibrated']=count*units_per_pixel**2
    return result


def export_saved_masks(output):
    from output_naming import result_file
    output=Path(output)
    settings=json.loads((output/'settings.json').read_text(encoding='utf-8'))
    fps=float(settings['fps']);parameters=settings.get('parameters',{})
    series=result_file(output,'actomyosin_results.csv');records={}
    if series.exists():
        with series.open(encoding='utf-8-sig',newline='') as f:
            records={int(r['frame']):r for r in csv.DictReader(f)}
    rows=[]
    for path in sorted((output/'checks').glob('mask_*.png')):
        index=int(path.stem.split('_')[-1]);record=records.get(index,{})
        mask=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
        if mask is None:raise ValueError(f'Cannot read {path}')
        metrics=mask_metrics(mask,record.get('measurement_method'),parameters.get('units_per_pixel'))
        rows.append(dict(frame=index,video_time_s=index/fps,mask_file=path.name,
            measurement_status=record.get('status','unknown'),**metrics))
    if not rows:raise ValueError('No mask_*.png files found')
    stem=output.name+'_白ピクセル面積';version=0
    while True:
        destination=output/(stem+(f'_ver{version}' if version else '')+'.csv')
        try:f=destination.open('x',encoding='utf-8-sig',newline='');break
        except FileExistsError:version+=1
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    return destination,rows


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('output');args=parser.parse_args()
    destination,rows=export_saved_masks(args.output)
    print(destination)
    for row in rows:
        if row['frame']==900:print(json.dumps(row,ensure_ascii=False))
    print(f'Counted {len(rows)} masks. Centerline mask area is not whole-filament area.')
