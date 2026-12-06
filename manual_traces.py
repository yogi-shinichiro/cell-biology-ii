"""Exact-frame, video-bound manual polylines in original full-frame pixels."""
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def video_identity(video):
    path = Path(video).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def trace_file_for(video, directory):
    identity = video_identity(video)
    key = json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return Path(directory) / (hashlib.sha256(key).hexdigest()[:24] + ".json")


def load_traces(path, video):
    if path is None or not Path(path).exists():
        return {"version": 2, "video": video_identity(video), "frames": {}}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") not in (1, 2) or data.get("video") != video_identity(video):
        raise ValueError("手動補正ファイルと動画が一致しません。別の動画の補正は使用できません。")
    if not isinstance(data.get("frames"), dict):
        raise ValueError("手動補正ファイルの形式が不正です。")
    return data


def validated_points(points, width, height):
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        raise ValueError("糸の端から端まで、2点以上クリックしてください。曲がりに沿って点を増やしてください。")
    clean = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("点の座標が不正です。")
        x, y = map(float, point)
        if not math.isfinite(x) or not math.isfinite(y) or not (0 <= x <= width-1 and 0 <= y <= height-1):
            raise ValueError("動画の外にある点は保存できません。")
        if not clean or [x, y] != clean[-1]:
            clean.append([x, y])
    if len(clean) < 2:
        raise ValueError("異なる位置に2点以上指定してください。")
    return clean


def polyline_length(points):
    return sum(math.hypot(b[0]-a[0], b[1]-a[1]) for a, b in zip(points, points[1:]))


def validated_segments(segments, width, height):
    if not isinstance(segments, (list, tuple)):
        raise ValueError("線のデータが不正です。")
    clean = []
    for i, points in enumerate(segments):
        if not isinstance(points, (list, tuple)):
            raise ValueError(f"線{i+1}のデータが不正です。")
        if not points:  # An unused new-line placeholder is not a measurement.
            continue
        try:
            clean.append(validated_points(points, width, height))
        except ValueError as exc:
            raise ValueError(f"線{i+1}：{exc}") from exc
    if not clean:
        raise ValueError("糸に沿って2点以上クリックし、1本以上の線を作ってください。")
    return clean


def record_segments(record, width, height):
    segments = record.get('segments')
    if segments is None:
        segments = [record.get('points', [])]  # Read existing single-line corrections.
    return validated_segments(segments, width, height)


def segments_length(segments):
    return sum(polyline_length(points) for points in segments)


def save_trace(path, video, frame_index, points, width, height, fps):
    return save_segments(path, video, frame_index, [points], width, height, fps)


def save_segments(path, video, frame_index, segments, width, height, fps, source='manual_drawn', assistance=None):
    if frame_index < 0 or not isinstance(frame_index, int):
        raise ValueError("フレーム番号が不正です。")
    segments = validated_segments(segments, width, height)
    if source not in {'manual_drawn','ai_assisted_reviewed','ai_auto_saved'}:
        raise ValueError('補正の作成方法が不正です。')
    if source in {'ai_assisted_reviewed','ai_auto_saved'} and not isinstance(assistance,dict):
        raise ValueError('AI下書きの記録が必要です。')
    data = load_traces(path, video)
    data['version'] = 2
    data["frames"][str(frame_index)] = {
        "segments": segments, "width": width, "height": height, "fps": fps,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "manual_polyline", "length_px": segments_length(segments), "source":source}
    if assistance is not None:
        details=dict(assistance)
        if source=='ai_assisted_reviewed':details['reviewed_on_save']=True
        if source=='ai_auto_saved':details.update(reviewed_on_save=False,requires_human_review=True,saved_automatically=True)
        data['frames'][str(frame_index)]['assistance']=details
    if len(segments) == 1:
        data['frames'][str(frame_index)]['points'] = segments[0]
    write_traces(path, data)
    return data


def write_traces(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def delete_trace(path, video, frame_index):
    data = load_traces(path, video)
    data["frames"].pop(str(frame_index), None)
    write_traces(path, data)
