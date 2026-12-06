"""Process all eligible saved results; retain a resumable per-folder report."""
import csv,json,os,subprocess,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tmp/python_deps'))
from output_naming import result_file


def run(parent):
    parent=Path(parent);reports=[];jobs=[];logs=ROOT/'tmp/saved_area_batch_logs';logs.mkdir(exist_ok=True)
    for source in sorted(parent.iterdir()):
        if not source.is_dir() or (source/'source_result.json').exists() or '_面積解析' in source.name:continue
        reason=''
        try:
            settings=json.loads((source/'settings.json').read_text(encoding='utf-8'))
            if not result_file(source,'actomyosin_results.csv').exists():reason='解析CSVなし'
            elif not next((source/'checks').glob('mask_*.png'),None):reason='マスクなし'
            elif not Path(settings['video']).exists():reason='元動画なし'
        except (OSError,ValueError,KeyError) as e:reason='設定なし／形式不明'
        if reason:reports.append(dict(source=source.name,status='対象外',output='',detail=reason))
        else:jobs.append(source)
    def work(source):
        print('START '+source.name,flush=True);log=logs/(source.name+'.log')
        env=os.environ.copy();env['PYTHONIOENCODING']='utf-8';env['PYTHONPATH']=str(ROOT/'tmp/python_deps')
        with log.open('w',encoding='utf-8') as f:
            result=subprocess.run([sys.executable,'-S','-u',str(ROOT/'analyze_saved_areas.py'),str(source),'--reuse'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        output=''
        if result.returncode==0:
            for candidate in source.parent.glob(source.name+'_面積解析*'):
                marker=candidate/'source_result.json'
                if marker.exists() and (not output or marker.stat().st_mtime_ns>(Path(output)/'source_result.json').stat().st_mtime_ns):output=str(candidate.resolve())
        print(('DONE ' if result.returncode==0 else 'FAILED ')+source.name,flush=True)
        return dict(source=source.name,status='完了' if result.returncode==0 else '失敗',output=output,detail=str(log.resolve()))
    def save():
        target=parent/'面積追加解析_一覧.csv'
        with target.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['source','status','output','detail']);writer.writeheader();writer.writerows(sorted(reports,key=lambda r:r['source']))
    with ThreadPoolExecutor(max_workers=2) as executor:
        for future in as_completed([executor.submit(work,p) for p in jobs]):reports.append(future.result());save()
    save();print(json.dumps(reports,ensure_ascii=False),flush=True)
    return reports


if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'local_results')
