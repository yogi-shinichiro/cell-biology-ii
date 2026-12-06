"""Projected mask area and raw grayscale photometry, not mass or absorbance.

Manual outlines are separate from centerline traces. A fixed ROI integral is
independent of thresholded segmentation and survives detection/tracking failure.
"""
import json
import time
import uuid
from pathlib import Path
from datetime import datetime,timezone
import cv2
import numpy as np
from manual_traces import trace_file_for,video_identity
from roi_geometry import validate_polygon,polygon_mask


def annotation_path(video,root):
    return trace_file_for(video,Path(root)/'area_annotations')


def load_annotations(path,video):
    if path is None or not Path(path).exists():
        return {'version':1,'video':video_identity(video),'background_polygon':None,'frames':{}}
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('version')!=1 or data.get('video')!=video_identity(video):
        raise ValueError('面積・濃さの指定と動画が一致しません。')
    return data


def polygons(record):
    return record.get('polygons') or [record['polygon']]


def save_polygon(path,video,polygon,width,height,index=None,append=False):
    points=validate_polygon(polygon,width,height);data=load_annotations(path,video)
    if index is None:data['background_polygon']=points
    else:
        if not isinstance(index,int) or index<0:raise ValueError('フレーム番号が不正です。')
        parts=polygons(data['frames'][str(index)])+[points] if append and str(index) in data['frames'] else [points]
        data['frames'][str(index)]={'polygon':parts[0],'polygons':parts,'width':width,'height':height,
            'source':'manual_outline','updated_at_utc':datetime.now(timezone.utc).isoformat()}
    if data.get('background_polygon'):
        bg=region_mask((height,width),data['background_polygon'])
        for r in data['frames'].values():
            for part in polygons(r):
                if np.any(bg&region_mask((height,width),part)):
                    raise ValueError('背景と糸の面積輪郭が重なっています。動画の全時刻で糸が入らない背景を選んでください。')
    write_annotations(path,data)
    return data


def write_annotations(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex[:8]+'.tmp')
    if p.exists():p.with_suffix('.previous.json').write_bytes(p.read_bytes())
    t.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    # OneDrive/virus scanning can briefly lock a newly created destination.
    # Keep the old file intact and retry atomic replacement; never truncate it.
    for attempt in range(6):
        try:
            t.replace(p);break
        except PermissionError:
            if attempt==5:raise
            time.sleep(.05*2**attempt)


def region_mask(shape,points):
    h,w=shape
    points=validate_polygon(points,w,h)
    return polygon_mask((0,0,w,h),points)>0


def measure(frame,roi,args,index,detected_mask=None,detection_status=None,method=None):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype(np.float64)
    h,w=gray.shape;x,y,rw,rh=roi
    fixed=np.zeros((h,w),bool)
    if getattr(args,'roi_polygon',None):fixed=region_mask(gray.shape,args.roi_polygon)
    else:fixed[y:y+rh,x:x+rw]=True
    annotations=getattr(args,'_area_data',{})
    bgpoints=annotations.get('background_polygon');bg=region_mask(gray.shape,bgpoints) if bgpoints else np.zeros_like(fixed)
    fixed&=~bg
    record=annotations.get('frames',{}).get(str(index))
    source='not_available';object_mask=np.zeros_like(fixed);extraction={}
    if record:
        if record.get('width')!=w or record.get('height')!=h:raise ValueError('面積の輪郭と画像サイズが一致しません。')
        for part in polygons(record):object_mask|=region_mask(gray.shape,part)
        source='manual_outline'
    elif detected_mask is not None and detection_status=='ok' and method in {'manual_polyline','reference_guided_automatic'}:
        from filament_area import extract_region
        candidate,extraction=extract_region(gray[y:y+rh,x:x+rw],detected_mask,fixed[y:y+rh,x:x+rw],
            args.polarity,getattr(args,'visibility_min_contrast',3.))
        if candidate.any():
            object_mask[y:y+rh,x:x+rw]=candidate;source='centerline_seeded_candidate'
    elif detected_mask is not None and detection_status=='ok' and method!='not_requested':
        object_mask[y:y+rh,x:x+rw]=detected_mask>0;source='automatic_candidate'
    n=int(object_mask.sum());nf=int(fixed.sum());nb=int(bg.sum())
    row={'area_source':source,'area_status':'ok' if n else 'outline_not_available',
        'area_px2':n if n else np.nan,'fixed_region_area_px2':nf,'background_area_px2':nb,
        'object_mean_gray':float(gray[object_mask].mean()) if n else np.nan,
        'fixed_mean_gray':float(gray[fixed].mean()) if nf else np.nan,
        'object_background_contrast':np.nan,'object_integrated_contrast':np.nan,
        'fixed_background_contrast':np.nan,'fixed_integrated_contrast':np.nan,
        'background_mean_gray':np.nan,'fixed_signal_status':'background_not_selected',
        'visible_area_above_threshold_px2':np.nan}
    from mask_area import mask_metrics
    row.update(mask_metrics(detected_mask,method,getattr(args,'units_per_pixel',None)))
    row.update(extraction)
    if source in {'automatic_candidate','centerline_seeded_candidate'}:row['area_status']='unverified_automatic_candidate'
    if extraction.get('area_extraction_status')=='candidate_search_limit':row['area_status']='candidate_touches_search_limit'
    if n:
        row['object_saturated_fraction']=float(np.mean((gray[object_mask]<=0)|(gray[object_mask]>=255)))
        row['outline_outside_fixed_region']=bool(np.any(object_mask&~fixed))
    if nb>=30 and nf:
        background=float(gray[bg].mean());std=float(gray[bg].std());sign=-1 if args.polarity=='dark' else 1
        delta=(gray-background)*sign
        row.update(background_mean_gray=background,background_std_gray=std,
            fixed_background_contrast=float(delta[fixed].mean()),
            fixed_integrated_contrast=float(delta[fixed].sum()),fixed_signal_status='roi_measurement_requires_review',
            visible_area_above_threshold_px2=int(np.count_nonzero(delta[fixed]>=getattr(args,'visibility_min_contrast',3.))))
        if n and np.any(object_mask&bg):
            row['area_status']='outline_overlaps_background'
        elif n:
            row['object_background_contrast']=float(delta[object_mask].mean())
            row['object_integrated_contrast']=float(delta[object_mask].sum())
        if row.get('outline_outside_fixed_region'):row['fixed_signal_status']='outline_outside_fixed_region'
    elif bgpoints:
        row['fixed_signal_status']='insufficient_background_pixels'
    if getattr(args,'units_per_pixel',None):
        row['area_calibrated']=row['area_px2']*args.units_per_pixel**2
        row['area_unit']=getattr(args,'unit','unit')+'^2'
    return row,object_mask,bg,fixed


def overlay(frame,object_mask,bg,fixed,source):
    shown=frame.copy()
    for mask,color in [(fixed,(0,255,255)),(object_mask,(0,255,0)),(bg,(255,120,0))]:
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(shown,contours,-1,color,1)
    cv2.putText(shown,'Area: '+source+' / inspect outlines',(8,22),0,.5,(0,255,255),1)
    return shown


def export(rows,output,baseline_frame):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(output);df=pd.DataFrame(rows)
    for key in ('area_change_percent','object_signal_remaining_percent','fixed_signal_remaining_percent'):
        df[key]=np.nan
    reference=df.loc[df['frame']==baseline_frame]
    if not reference.empty:
        ref=reference.iloc[0]
        if np.isfinite(ref['area_px2']) and ref['area_px2']>0:
            same=df['area_source']==ref['area_source']
            df.loc[same,'area_change_percent']=(df.loc[same,'area_px2']-ref['area_px2'])/ref['area_px2']*100
        for col,target in [('object_integrated_contrast','object_signal_remaining_percent'),('fixed_integrated_contrast','fixed_signal_remaining_percent')]:
            if np.isfinite(ref[col]) and ref[col]>0:
                use=df[col]>=0
                if col.startswith('object'):use&=df['area_source']==ref['area_source']
                df.loc[use,target]=df.loc[use,col]/ref[col]*100
    df['reference_frame']=baseline_frame
    df.to_csv(out/'area_density_results.csv',index=False,encoding='utf-8-sig')
    time=df['time_from_atp_s'] if 'time_from_atp_s' in df and df['time_from_atp_s'].notna().any() else df['video_time_s']
    fig,axes=plt.subplots(4,1,figsize=(8,11),sharex=True)
    columns=['area_px2','object_background_contrast','object_integrated_contrast','fixed_integrated_contrast']
    labels=['Outline / candidate area (px^2)','Object - background (gray)','Object signal sum (gray*px^2)','Fixed ROI signal sum (gray*px^2)']
    for ax,col,label in zip(axes,columns,labels):
        if col.startswith('fixed'):
            ax.plot(time,df[col],'o-',markersize=3,label='Fixed region; inspect contamination')
        else:
            for source,name,marker in [('manual_outline','Human outline','o'),('automatic_candidate','Unverified automatic mask','x'),('centerline_seeded_candidate','Image area near centerline (unverified)','+')]:
                values=df[col].where(df['area_source']==source)
                if values.notna().any():ax.plot(time,values,marker+'-',markersize=3,label=name)
        ax.set_ylabel(label);ax.grid(alpha=.25)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
    axes[-1].set_xlabel('Time from ATP addition (s)' if 'time_from_atp_s' in df and df['time_from_atp_s'].notna().any() else 'Video time (s)')
    fig.tight_layout();fig.savefig(out/'area_density_plot.png',dpi=150);plt.close(fig)
    (out/'面積と濃さの説明.txt').write_text(
        'area_px2：人が囲んだ糸の領域、または自動検出の候補マスクの画素数。単位px²。\n'
        '中心線の場合は元画像の明るさから周囲の領域を抽出します。中心線自体の画素数を面積には使いません。\n'
        '離れた断片は別の輪郭として追加します。複数の輪郭の和集合を測り、重複は二重に数えません。\n'
        'area_source=manual_outlineは人の輪郭、automatic_candidateは未確認の自動候補です。\n'
        'centerline_seeded_candidateは中心線を案内に元画像から抽出した未確認の領域です。\n'
        'area_mask_*.pngの白が面積の対象、area_overlay_*.pngの緑がその輪郭です。\n'
        '探索幅の上限や画像端に触れる候補はcandidate_touches_search_limitとして記録します。\n'
        '濃さ=明るい糸では領域内の平均画素値－背景の平均画素値。暗い糸では符号を逆にします。\n'
        '従来の見えにくさは中心線近傍の中央値、この機能は面積領域内の平均です。別の指標です。\n'
        'object_integrated_contrast=面積×背景との差の平均=領域内の背景差引後の信号合計。\n'
        'fixed_integrated_contrastは測定範囲全体から背景領域を除いた固定領域での信号合計。\n'
        '固定領域は閾値で切らず、負の差も含めて合計します。検出・追跡失敗でも測定します。\n'
        'visible_area_above_threshold_px2は明るさの差が指定値以上の全画素数。糸の面積とは限りません。\n'
        'area_change_percentは基準からの面積変化（負が減少）。手動と自動の測定を混ぜて正規化しません。\n'
        'signal_remaining_percentは基準時の正の信号合計を100にした値。物質の残存率ではありません。\n'
        '基準が測れない場合、近くの時刻で代用せず正規化は空欄にします。\n'
        '薄くなると自動の検出面積も小さくなります。面積減少だけで収縮と断定できません。\n'
        '糸の輪郭が読める時点は人の輪郭＋平均濃さ＋固定領域の合計を見比べてください。\n'
        '固定領域に糸全体の移動先を含め、器具・反射・気泡の出入りを避けてください。\n'
        '背景は動画全体で糸や反射が入らず、糸の近くで照明の似た領域を選びます。\n'
        '透過率・吸光度・タンパク質濃度・質量・分解率を測っているわけではありません。\n'
        '照明、露出、ピント、反射、液面、重なり、奥行き方向の変形も影響します。\n'
        '例：面積と濃さが共に低下すれば、投影領域と画像信号が共に低下したとは言えますが、原因は断定できません。\n',encoding='utf-8-sig')
    return df
