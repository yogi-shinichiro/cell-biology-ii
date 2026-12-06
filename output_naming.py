"""Video-based result names, with atomic version allocation and legacy lookup."""
import json
from pathlib import Path
import re


def make_output_directory(video, parent):
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', Path(video).stem).rstrip(' .') or 'video'
    if stem.split('.')[0].upper() in {'CON', 'PRN', 'AUX', 'NUL', *[f'COM{i}' for i in range(1, 10)], *[f'LPT{i}' for i in range(1, 10)]}:
        stem = '_' + stem
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    version = 0
    while True:
        name = stem if version == 0 else f'{stem}_ver{version}'
        target = parent / name
        try:
            target.mkdir()
            return target
        except FileExistsError:
            version += 1


def finalize_result_names(output, prefix):
    if not prefix:
        return
    if prefix in {'.', '..'} or re.search(r'[<>:"/\\|?*\x00-\x1f]', prefix) or prefix.endswith((' ', '.')):
        raise ValueError('Output prefix must be a plain Windows filename without an extension')
    output = Path(output)
    has_series = (output / 'actomyosin_results.csv').exists()
    names = {
        'actomyosin_results.csv': prefix + '.csv',
        'addition_summary.csv': prefix + ('_添加直前と最終.csv' if has_series else '.csv'),
        'contraction_plot.png': prefix + '_収縮グラフ.png',
        'visibility_results.csv': prefix + '_見えにくさ.csv',
        'visibility_plot.png': prefix + '_見えにくさグラフ.png',
        'area_density_results.csv': prefix + '_面積と濃さ.csv',
        'area_density_plot.png': prefix + '_面積と濃さグラフ.png',
        'reference_candidates.json': prefix + '_自動検出候補.json',
        '面積と濃さの説明.txt': prefix + '_面積と濃さの説明.txt',
        '見えにくさの説明.txt': prefix + '_見えにくさの説明.txt',
        '添加直前と最終の結果.txt': prefix + '_添加直前と最終.txt',
        'preview_frame.jpg': prefix + '_範囲確認.jpg',
    }
    plan = [(original, output / original, output / renamed)
            for original, renamed in names.items() if (output / original).exists()]
    sources = {source for _, source, _ in plan}
    for _, source, destination in plan:
        if destination.exists() and destination not in sources:
            raise FileExistsError(f'Result already exists: {destination}')
    # Stage all sources so a video named "addition_summary" cannot collide
    # with an internal file that still needs to be renamed.
    staging = output / '.result_rename'
    staging.mkdir()
    files = {}
    staged = []
    try:
        for i, (original, source, destination) in enumerate(plan):
            temporary = staging / f'{i}.tmp'
            source.rename(temporary)
            staged.append((original, source, destination, temporary))
        for original, source, destination, temporary in staged:
            temporary.rename(destination)
            files[original] = destination.name
    except OSError:
        # Bring completed destinations back into staging first, then restore.
        for original, source, destination, temporary in staged:
            if not temporary.exists() and destination.exists():
                destination.rename(temporary)
        for original, source, destination, temporary in staged:
            if temporary.exists():
                temporary.rename(source)
        raise
    finally:
        if staging.exists() and not any(staging.iterdir()):
            staging.rmdir()
    (output / 'result_files.json').write_text(json.dumps({'files': files}, ensure_ascii=False, indent=2), encoding='utf-8')


def result_file(output, original):
    output = Path(output)
    manifest = output / 'result_files.json'
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding='utf-8'))
        name = data.get('files', {}).get(original, original)
        if Path(name).name != name or name in {'.', '..'}:
            raise ValueError('Invalid result filename')
        return output / name
    return output / original


def has_result_file(output, original):
    manifest = Path(output) / 'result_files.json'
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding='utf-8'))
        if original not in data.get('files', {}):
            return False
    return result_file(output, original).exists()
