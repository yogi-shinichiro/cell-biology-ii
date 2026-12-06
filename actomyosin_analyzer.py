"""Single-filament 2-D contraction analysis (Python 3.10+).

Colab: !pip install opencv-python-headless numpy pandas matplotlib scikit-image
Preview: !python actomyosin_analyzer.py --video "movie.mp4" --preview-only
Analyze: !python actomyosin_analyzer.py --video "movie.mp4" --roi X Y W H \
    --baseline-sec 25 --atp-sec 30

Baseline must be explicitly chosen. For a movie starting after ATP addition,
--baseline-sec 0 --atp-sec 0 measures change from the initial frame only.
Lengths are projected image-plane estimates, not validated physical lengths.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


def save_image(path, image):
    # imencode supports Japanese Windows paths through pathlib.write_bytes.
    ok, buf = cv2.imencode(Path(path).suffix, image)
    if not ok:
        raise RuntimeError(f"Cannot encode {path}")
    Path(path).write_bytes(buf.tobytes())


def skeleton_graph(points):
    graph = {p: {} for p in points}
    for y, x in points:
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            q = (y + dy, x + dx)
            if q not in points:
                continue
            if dy and dx and ((y, x + dx) in points or (y + dy, x) in points):
                continue
            weight = math.hypot(dy, dx)
            graph[(y, x)][q] = weight
            graph[q][(y, x)] = weight
    return graph


def fill_small_holes(mask, max_area):
    """Fill enclosed background islands only; retain large loops and gaps."""
    if max_area <= 0:
        return mask.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(255-mask, connectivity=8)
    border = set(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    cleaned = mask.copy()
    for i in range(1, n):
        if i not in border and stats[i, cv2.CC_STAT_AREA] <= max_area:
            cleaned[labels == i] = 255
    return cleaned


def centerline_length(mask, spur_length=12.0, details=None):
    """Weighted skeleton edges; reject branching/closed/degenerate shapes.

    Remove short terminal spurs only; never choose a path through a large fork.
    Suppress diagonal shortcuts where an orthogonal connecting pixel exists.
    Horizontal/vertical steps count 1 pixel and diagonals sqrt(2) pixels.
    """
    from skimage.morphology import skeletonize
    skel = skeletonize(mask > 0)
    points = set(zip(*np.nonzero(skel)))
    original_count = len(points)
    # One pass prevents iterative deletion of progressively larger structures.
    graph = skeleton_graph(points)
    remove = set()
    for end in [p for p in graph if len(graph[p]) == 1]:
        path, previous, current, distance = [end], None, end, 0.0
        while True:
            choices = [q for q in graph[current] if q != previous]
            if len(choices) != 1:
                break
            following = choices[0]
            distance += graph[current][following]
            previous, current = current, following
            if len(graph[current]) != 2:
                break
            path.append(current)
        if len(graph[current]) > 2 and distance <= spur_length:
            remove.update(path)  # Keep junction pixel itself.
    points -= remove
    graph = skeleton_graph(points)
    skel[:] = False
    for p in points:
        skel[p] = True
    degrees = {p: len(neighbors) for p, neighbors in graph.items()}
    length = sum(sum(neighbors.values()) for neighbors in graph.values()) / 2
    if details is not None:
        details["pruned_skeleton_pixels"] = original_count-len(points)
    ends = sum(v == 1 for v in degrees.values())
    if len(points) < 2 or any(v == 0 for v in degrees.values()):
        status = "degenerate_skeleton"
    elif any(v > 2 for v in degrees.values()):
        status = "branched_skeleton"
    elif ends != 2:
        status = "closed_or_ambiguous_skeleton"
    else:
        status = "ok"
    return (length if status == "ok" else np.nan), skel, status


def segment(frame, roi, args, previous):
    x, y, w, h = roi
    crop = frame[y:y+h, x:x+w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # A top/black-hat extracts thin structures under uneven illumination.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (args.background_size, args.background_size))
    op = cv2.MORPH_BLACKHAT if args.polarity == "dark" else cv2.MORPH_TOPHAT
    enhanced = cv2.morphologyEx(gray, op, kernel)
    polygon = getattr(args, "roi_polygon", None)
    region = None
    if polygon:
        from roi_geometry import polygon_mask
        region = polygon_mask(roi, polygon)
        if not np.any(region):
            raise ValueError("多角形の測定範囲が空です。")
    thresh = args.threshold if args.threshold is not None else 0
    mode = cv2.THRESH_BINARY if args.threshold is not None else cv2.THRESH_BINARY | cv2.THRESH_OTSU
    learning_model=getattr(args,"learning_model",None)
    model_report=None
    if learning_model:
        from filament_learning import predict_in_roi
        probability,model_report=predict_in_roi(learning_model,frame,roi)
        used_threshold=getattr(args,"model_threshold",None)
        if used_threshold is None:
            used_threshold=model_report.get('inference_threshold',.5)
        binary=(probability>=used_threshold).astype(np.uint8)*255
    elif region is not None and args.threshold is None:
        # Estimate Otsu's threshold from polygon pixels only, not exterior reflections.
        used_threshold, _ = cv2.threshold(enhanced[region > 0].reshape(-1, 1), 0, 255, mode)
        _, binary = cv2.threshold(enhanced, used_threshold, 255, cv2.THRESH_BINARY)
    else:
        used_threshold, binary = cv2.threshold(enhanced, thresh, 255, mode)
    if region is not None:
        binary[region == 0] = 0
    n, labels, stats, centers = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= args.min_area]
    mask = np.zeros_like(binary)
    skel = np.zeros_like(binary, dtype=bool)
    info = {"threshold_used": used_threshold, "candidate_count": len(candidates), "measurement_method": "automatic"}
    if learning_model:
        info['measurement_method']='deep_learning'
        info['learning_model']=str(Path(learning_model).resolve())
        info['learning_model_validated_for_length']=False
        if getattr(args,'video',None):
            from learning_data import group_id
            info['learning_model_seen_video']=group_id(args.video) in model_report.get('training_video_groups',[])
    if polygon:
        info["roi_polygon_json"] = json.dumps(polygon)
    if not candidates:
        return np.nan, mask, skel, "no_detection", previous, info
    if previous is None:
        candidates.sort(key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)
    else:
        candidates.sort(key=lambda i: float(np.linalg.norm(centers[i] - previous)))
    chosen = candidates[0]
    mask[labels == chosen] = 255
    cleaned = fill_small_holes(mask, getattr(args, "max_hole_area", 36))
    if region is not None:
        cleaned[region == 0] = 0
    info["filled_hole_pixels"] = int(np.count_nonzero(cleaned)-np.count_nonzero(mask))
    mask = cleaned
    center = centers[chosen]
    length, skel, status = centerline_length(mask, getattr(args, "max_spur_length", 12.0), info)
    yy, xx = np.nonzero(mask)
    edge_clearance = int(min(xx.min(), yy.min(), w-1-xx.max(), h-1-yy.max()))
    if region is not None:
        from roi_geometry import boundary_clearance
        edge_clearance = boundary_clearance(region, mask)
    info["roi_edge_clearance_px"] = edge_clearance
    info["near_roi_border"] = edge_clearance <= 8
    if previous is None and len(candidates) > 1:
        if stats[candidates[1], cv2.CC_STAT_AREA] >= 0.5 * stats[chosen, cv2.CC_STAT_AREA]:
            status = "ambiguous_candidates"
    if previous is not None:
        d0 = np.linalg.norm(center - previous)
        if d0 > args.max_move_px:
            status = "tracking_jump"
        elif len(candidates) > 1:
            d1 = np.linalg.norm(centers[candidates[1]] - previous)
            if d1 - d0 < args.ambiguity_px:
                status = "ambiguous_candidates"
    touches = np.any(mask[0]) or np.any(mask[-1]) or np.any(mask[:, 0]) or np.any(mask[:, -1])
    if region is not None:
        from roi_geometry import selection_boundary
        touches = np.any((mask > 0) & selection_boundary(region))
    if touches:
        status = "touches_roi_border"
    if status != "ok":
        length = np.nan
    else:
        previous = center
    return length, mask, skel, status, previous, info


def measure_frame(frame, roi, args, previous, index):
    """Exact manual measurements win; other frames may use image-guided detection."""
    if not getattr(args, "manual_traces", None) and not getattr(args, "_manual_data", {}).get("frames"):
        return segment(frame, roi, args, previous)
    from manual_traces import load_traces, record_segments, segments_length
    if not hasattr(args, "_manual_data"):
        trace_path = getattr(args, "manual_traces", None)
        args._manual_data = load_traces(trace_path, args.video) if trace_path else {"frames": {}}
    record = args._manual_data["frames"].get(str(index))
    if record is None:
        if args._manual_data['frames'] and not getattr(args,'no_reference_detection',True):
            from reference_detection import ReferenceDetector
            detector=getattr(args,'_reference_detector',None)
            if detector is None or detector.roi!=tuple(roi):
                if detector:detector.close()
                detector=ReferenceDetector(args,roi);args._reference_detector=detector
            return detector.detect(frame,index,previous)
        return segment(frame, roi, args, previous)
    height, width = frame.shape[:2]
    if record.get("width") != width or record.get("height") != height:
        raise ValueError("手動補正と動画の解像度が一致しません。")
    segments = record_segments(record, width, height)
    points = [point for segment in segments for point in segment]
    length = segments_length(segments)
    x, y, w, h = roi
    local = np.array(points, dtype=float)-[x, y]
    mask = np.zeros((h, w), np.uint8)
    lines = [np.rint(np.array(segment)-[x, y]).astype(np.int32) for segment in segments]
    cv2.polylines(mask, lines, False, 255, 1)
    clearance = float(min(local[:, 0].min(), local[:, 1].min(),
                          w-1-local[:, 0].max(), h-1-local[:, 1].max()))
    info = {"measurement_method": "manual_polyline", "manual_points_count": len(points),
            "manual_source":record.get('source','manual_drawn'),
            "manual_points_json": json.dumps(points) if len(segments) == 1 else "",
            "manual_segments_json": json.dumps(segments), "manual_segments_count": len(segments),
            "manual_segment_lengths_px": json.dumps([segments_length([segment]) for segment in segments]),
            "manual_updated_at_utc": record.get("updated_at_utc", ""),
            "roi_edge_clearance_px": clearance, "near_roi_border": clearance <= 8,
            "manual_outside_roi": clearance < 0}
    polygon = getattr(args, "roi_polygon", None)
    if polygon:
        from roi_geometry import polygon_mask, boundary_clearance
        region = polygon_mask(roi, polygon)
        outside = clearance < 0 or bool(np.any((mask > 0) & (region == 0)))
        info["roi_polygon_json"] = json.dumps(polygon)
        info["manual_outside_polygon"] = outside
        info["near_roi_border"] = outside or (bool(np.any(mask)) and boundary_clearance(region, mask) <= 8)
    return length, mask, mask > 0, "ok", local.mean(axis=0), info


def measurement_overlay(frame, roi, skel, info, time_s, status):
    x, y, w, h = roi
    method = info.get("measurement_method", "automatic")
    if method == "manual_polyline":
        segments = (json.loads(info["manual_segments_json"]) if info.get("manual_segments_json")
                    else [json.loads(info["manual_points_json"])])
        points = np.array([point for segment in segments for point in segment])
        height, width = frame.shape[:2]
        x = max(0, int(np.floor(points[:, 0].min()))-10)
        y = max(0, int(np.floor(points[:, 1].min()))-25)
        right = min(width, int(np.ceil(points[:, 0].max()))+11)
        bottom = min(height, int(np.ceil(points[:, 1].max()))+11)
        overlay = frame[y:bottom, x:right].copy()
        lines = [np.rint(np.array(segment)-[x, y]).astype(np.int32) for segment in segments]
        cv2.polylines(overlay, lines, False, (0, 0, 255), 1)
    else:
        overlay = frame[y:y+h, x:x+w].copy()
        overlay[skel] = (0,165,255) if method=='reference_guided_automatic' and status!='ok' else (0,0,255)
        if info.get("near_roi_border") and not info.get("roi_polygon_json"):
            cv2.rectangle(overlay, (0, 0), (w-1, h-1), (0, 255, 255), 1)
    if info.get("roi_polygon_json"):
        polygon = np.array(json.loads(info["roi_polygon_json"]), dtype=np.int32)-[x, y]
        cv2.polylines(overlay, [polygon.astype(np.int32)], True,
                      (0, 255, 255) if info.get("near_roi_border") else (0, 255, 0), 1)
    if info.get('visibility_points_json'):
        points = json.loads(info['visibility_points_json'])
        for px, py in points[::max(1, len(points)//25)]:
            px, py = int(px-x), int(py-y)
            if 0 <= px < overlay.shape[1] and 0 <= py < overlay.shape[0]:
                cv2.circle(overlay, (px, py), 2, (255, 255, 0), 1)
    cv2.putText(overlay, f"{time_s:.3f}s {status} {method}", (5, 18), 0, 0.4, (0, 255, 255), 1)
    return overlay


def sample_frame(cap, time_s, fps, count):
    index = min(max(int(round(time_s * fps)), 0), count - 1)
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
        raise RuntimeError(f"Cannot seek to frame {index}")
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Cannot read frame {index}")
    return frame, index, index / fps


def preview(frame, roi, path, polygon=None):
    shown = frame.copy()
    height, width = frame.shape[:2]
    if polygon:
        from roi_geometry import polygon_mask
        region = polygon_mask((0, 0, width, height), polygon)
        shown[region == 0] = (shown[region == 0]*0.35).astype(np.uint8)
    for x in range(0, width, 100):
        cv2.line(shown, (x, 0), (x, height-1), (100, 100, 100), 1)
        cv2.putText(shown, str(x), (x+3, 22), 0, 0.5, (0, 255, 255), 1)
    for y in range(0, height, 100):
        cv2.line(shown, (0, y), (width-1, y), (100, 100, 100), 1)
        cv2.putText(shown, str(y), (3, max(40, y-3)), 0, 0.5, (0, 255, 255), 1)
    if polygon:
        cv2.polylines(shown, [np.array(polygon, dtype=np.int32)], True, (0, 255, 0), 2)
    elif roi:
        x, y, w, h = roi
        cv2.rectangle(shown, (x, y), (x+w-1, y+h-1), (0, 255, 0), 2)
    save_image(path, shown)


def preceding_frame(time_s, fps, count):
    """Last nominal frame strictly before an addition; -1 if none exists."""
    index = min(count-1, math.ceil(time_s*fps)-1)
    while index >= 0 and index/fps >= time_s:
        index -= 1
    return index


def addition_summary(cap, fps, count, args, out, export_contrast=True):
    """Independently measure frame 0, pre-addition frames and actual final frame.

    No interpolation, no replacement of failed measurements with nearby frames.
    The main time-series baseline is intentionally independent of this reference.
    """
    requested = sorted(set(args.addition_times if args.addition_times is not None else [args.atp_sec]))
    requests = [("before_addition", t, preceding_frame(t, fps, count)) for t in requested]
    requests.append(("final", None, count-1))
    indices = sorted({0, *[i for _, _, i in requests if i >= 0]})
    checks = out / "addition_checks"
    checks.mkdir(exist_ok=True)
    from visibility_analysis import VisibilityTracker
    visibility = VisibilityTracker(args)
    cache, previous = {}, None
    area_rows=[]
    import area_density
    for index in indices:
        frame, actual_index, time_s = sample_frame(cap, index/fps, fps, count)
        measured = measure_frame(frame, args.roi, args, previous, actual_index)
        ar,am,ab,af=area_density.measure(frame,args.roi,args,actual_index,measured[1],measured[3],measured[5].get('measurement_method'))
        measured[5].update({k:v for k,v in ar.items() if k.startswith('mask_') or k in {'area_px2','area_source','area_status','area_calibrated','area_unit'}})
        area_rows.append(dict(ar,frame=actual_index,video_time_s=time_s,time_from_atp_s=time_s-args.atp_sec if args.atp_sec is not None else np.nan))
        save_image(checks/f'area_overlay_{actual_index:07d}.png',area_density.overlay(frame,am,ab,af,ar['area_source']))
        save_image(checks/f'area_mask_{actual_index:07d}.png',am[args.roi[1]:args.roi[1]+args.roi[3],args.roi[0]:args.roi[0]+args.roi[2]].astype(np.uint8)*255)
        length, mask, skel, status, next_previous, info = visibility.apply(frame, args.roi, measured)
        if getattr(args,'_reference_detector',None):args._reference_detector.finalize_frame(actual_index,status)
        if status == 'ok':
            previous = next_previous
        overlay = measurement_overlay(frame, args.roi, skel, info, time_s, status)
        image_name = f"addition_checks/overlay_{actual_index:07d}.png"
        save_image(out / image_name, overlay)
        save_image(checks / f"mask_{actual_index:07d}.png", mask)
        cache[index] = {"length_px": length, "status": status, "frame": actual_index,
                        "video_time_s": time_s, "overlay_image": image_name, **info}
    if export_contrast:
        import pandas as pd
        from visibility_analysis import export_visibility
        contrast_rows = [dict(value, time_from_atp_s=value['video_time_s']-args.atp_sec
                              if args.atp_sec is not None else np.nan) for value in cache.values()]
        export_visibility(pd.DataFrame(contrast_rows), out)
        area_density.export(area_rows,out,0)
    initial = cache[0]
    reference_ok = initial["status"] == "ok" and np.isfinite(initial["length_px"]) and initial["length_px"] > 0
    rows = []
    for phase, time_s, index in requests:
        measurement = cache.get(index, {"length_px": np.nan, "status": "no_pre_addition_frame",
                                        "frame": "", "video_time_s": "", "overlay_image": ""})
        status = measurement["status"]
        contraction = np.nan
        if status == "ok":
            if reference_ok:
                contraction = (initial["length_px"]-measurement["length_px"])/initial["length_px"]*100
            else:
                status = "initial_reference_failed"
        rows.append({"phase": phase, "addition_time_requested_s": time_s if time_s is not None else "",
                     **measurement, "status": status, "reference_frame": 0,
                     "reference_video_time_s": 0.0, "reference_length_px": initial["length_px"],
                     "reference_status": initial["status"], "contraction_from_start_percent": contraction,
                     "reference_measurement_method": initial.get("measurement_method", "automatic"),
                     "reference_overlay_image": initial["overlay_image"]})
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "addition_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if isinstance(value, (float, np.floating)) and not math.isfinite(value) else value
                             for key, value in row.items()})
    lines = ["添加直前・最終の収縮率", "", "基準：動画の最初のフレーム（0秒）",
             "計算式：(先頭の長さ − 測定時の長さ) ÷ 先頭の長さ × 100", ""]
    if reference_ok:
        lines.append(f"先頭の推定長さ：{initial['length_px']:.2f} px")
    else:
        lines.append(f"先頭フレームの検出に失敗：{initial['status']}。収縮率は測定不可です。")
    for row in rows:
        label = (f"添加 {row['addition_time_requested_s']:g} 秒の直前" if row["phase"] == "before_addition"
                 else "動画の最後")
        lines += ["", label]
        if row["video_time_s"] != "":
            lines.append(f"  実際の測定時刻：{row['video_time_s']:.6f} 秒（フレーム {row['frame']}）")
        if row["status"] == "ok":
            lines += [f"  推定長さ：{row['length_px']:.2f} px",
                      f"  動画先頭からの収縮率：{row['contraction_from_start_percent']:.2f} %"]
            lines.append(f"  測定方法：{row.get('measurement_method', 'automatic')}（基準：{initial.get('measurement_method', 'automatic')}）")
            if row.get('manual_segments_count', 0) > 1:
                lines.append(f"  手動の線{row['manual_segments_count']}本の長さの合計です（線間の距離は含めません）。")
        else:
            lines.append(f"  測定不可：{row['status']}")
        if row.get("near_roi_border"):
            lines.append("  注意：対象が範囲の端まで8px以内にあります。")
    lines += ["", "正は短縮、負は見かけの伸長です。", "見えにくさは別のCSV・グラフに記録します。透明度そのものではありません。",
              "時刻の間隔が大きいと、見えにくさの追跡が外れる場合があります。通常の時系列解析か、各時刻の手動補正で確認してください。",
              "addition_checks内で、先頭・添加直前・最後の赤線を必ず確認してください。",
              "測定失敗時に近くの時刻で代用する処理や、欠損を埋める処理は行っていません。",
              "ここでの基準は動画の先頭です。通常のグラフ・CSVの『基準時刻』とは異なる場合があります。"]
    (out / "添加直前と最終の結果.txt").write_text("\n".join(lines), encoding="utf-8-sig")
    valid = sum(row["status"] == "ok" for row in rows)
    if getattr(args,'_reference_detector',None):args._reference_detector.save(out)
    print(f"Addition summary: {valid}/{len(rows)} measurements passed; reference=frame 0.")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", default="GTP 25u ATP 500u.mp4")
    p.add_argument("--output", default="actomyosin_output")
    p.add_argument("--output-prefix", help="Video-based basename for user-facing result files")
    p.add_argument("--preview-only", action="store_true")
    p.add_argument("--preview-sec", type=float, default=0)
    p.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    p.add_argument("--roi-polygon", type=json.loads, help="Polygon vertices as JSON [[x,y],...] in full-frame pixels")
    p.add_argument("--baseline-sec", type=float, help="Explicit reference frame time in seconds")
    p.add_argument("--atp-sec", type=float, help="ATP addition time in seconds")
    p.add_argument("--addition-times", type=float, nargs="+", help="Addition times for pre-addition and final summary")
    p.add_argument("--addition-summary-only", action="store_true", help="Measure frame 0, pre-addition and final only")
    p.add_argument('--area-only',action='store_true',help='Fixed ROI photometry and manual outline areas without requiring length detection')
    p.add_argument('--area-annotations',help='Video-bound background polygon and exact-frame object outlines')
    p.add_argument("--manual-traces", help="Video-bound exact-frame manual correction JSON")
    p.add_argument('--no-reference-detection',action='store_true',help='Disable automatic image-guided detection from saved corrections')
    p.add_argument("--learning-model",help="Experimental local model.pt trained with filament_learning.py")
    p.add_argument("--model-threshold",type=float,default=None,
                   help="Override the model's calibration-selected probability threshold")
    p.add_argument("--visibility-min-contrast", type=float, default=3.,
                   help="Minimum raw grayscale contrast for visibility quality checking (experimental)")
    p.add_argument("--interval", type=float, default=5)
    p.add_argument("--polarity", choices=["dark", "bright"], default="dark")
    p.add_argument("--threshold", type=float, help="0..255 on enhanced image; omit for per-frame Otsu")
    p.add_argument("--background-size", type=int, default=31)
    p.add_argument("--min-area", type=int, default=30)
    p.add_argument("--max-spur-length", type=float, default=12.0,
                   help="Maximum short terminal branch length to remove, px; 0 disables")
    p.add_argument("--max-hole-area", type=int, default=36,
                   help="Maximum enclosed hole area to fill, px squared; 0 disables")
    p.add_argument("--max-move-px", type=float, default=80)
    p.add_argument("--ambiguity-px", type=float, default=10)
    p.add_argument("--units-per-pixel", type=float, help="Calibration e.g. mm per pixel")
    p.add_argument("--unit", default="mm")
    a = p.parse_args()
    if a.area_only and a.addition_summary_only:p.error('area-only and addition-summary-only cannot be combined')
    values = [a.interval, a.preview_sec, a.max_move_px, a.ambiguity_px, a.max_spur_length,a.visibility_min_contrast]
    if a.model_threshold is not None:
        values.append(a.model_threshold)
    values += [v for v in (a.baseline_sec, a.atp_sec, a.threshold, a.units_per_pixel) if v is not None]
    values += a.addition_times or []
    if not all(math.isfinite(v) for v in values):
        p.error("All numeric parameters must be finite")
    if a.interval <= 0 or a.preview_sec < 0 or a.max_move_px <= 0 or a.ambiguity_px < 0:
        p.error("Invalid interval, preview time or tracking distance")
    if a.background_size < 3 or a.background_size % 2 == 0 or a.min_area < 1:
        p.error("background-size must be odd and >=3; min-area must be >=1")
    if a.max_spur_length < 0 or a.max_hole_area < 0:
        p.error("max-spur-length and max-hole-area must be >=0")
    if a.model_threshold is not None and not 0<a.model_threshold<1:
        p.error('model-threshold must be between 0 and 1')
    if not 0 < a.visibility_min_contrast <= 255:
        p.error('visibility-min-contrast must be in (0,255]')
    if a.learning_model and not Path(a.learning_model).is_file():
        p.error('Learning model file does not exist')
    if a.threshold is not None and not 0 <= a.threshold <= 255:
        p.error("threshold must be in [0,255]")
    if a.units_per_pixel is not None and a.units_per_pixel <= 0:
        p.error("units-per-pixel must be positive")
    if not a.preview_only and a.roi is None and a.roi_polygon is None:
        p.error("Analysis requires --roi X Y W H")
    if not a.preview_only and not a.addition_summary_only and (a.baseline_sec is None or a.atp_sec is None):
        p.error("Analysis requires --roi X Y W H --baseline-sec TIME --atp-sec TIME")
    if a.addition_summary_only and a.addition_times is None and a.atp_sec is None:
        p.error("Addition summary requires --addition-times TIME [TIME ...] or --atp-sec TIME")
    cap = cv2.VideoCapture(str(Path(a.video).resolve()))
    if not cap.isOpened():
        p.error(f"Cannot open video: {a.video}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or count <= 0:
            p.error("Video FPS/frame count unavailable; convert to constant frame rate first")
        end = (count - 1) / fps
        for t in (a.preview_sec, a.baseline_sec, a.atp_sec):
            if t is not None and not 0 <= t <= end:
                p.error(f"Time {t} is outside video [0, {end:.3f}]")
        for time_s in a.addition_times or []:
            if not 0 <= time_s <= count/fps:
                p.error(f"Addition time {time_s} is outside video [0, {count/fps:.3f}]")
        if not a.preview_only and not a.addition_summary_only and a.baseline_sec > a.atp_sec:
            p.error("baseline-sec must be <= atp-sec")
        if not a.preview_only and not a.addition_summary_only and a.baseline_sec < a.atp_sec:
            if round(a.baseline_sec * fps) / fps >= a.atp_sec:
                p.error("Rounded baseline frame is at/after ATP. Choose an earlier baseline-sec")
        out = Path(a.output)
        out.mkdir(parents=True, exist_ok=True)
        frame, _, _ = sample_frame(cap, a.preview_sec, fps, count)
        height, width = frame.shape[:2]
        if a.roi_polygon is not None:
            from roi_geometry import validate_polygon, polygon_bounds
            try:
                a.roi_polygon = validate_polygon(a.roi_polygon, width, height)
                a.roi = polygon_bounds(a.roi_polygon)
            except (TypeError, ValueError) as exc:
                p.error(str(exc))
        if a.roi:
            x, y, w, h = a.roi
            if x < 0 or y < 0 or w < 3 or h < 3 or x+w > width or y+h > height:
                p.error(f"ROI must fit within width={width}, height={height}")
        metadata = {"analyzer_version": "10.0", "video": str(Path(a.video).resolve()), "fps": fps, "frame_count": count,
                    "duration_sec": count/fps, "width": width, "height": height,
                    "timing": "nominal frame index / FPS; constant-frame-rate assumed",
                    "parameters": vars(a), "measurement": "2-D automatic skeleton / manual polyline pixel path estimate"}
        metadata['visibility_measurement'] = {'quantity':'local raw grayscale contrast, not optical transmittance',
            'background_annulus_px':[6,12], 'minimum_cnr':2., 'minimum_visible_fraction':.7,
            'minimum_tracked_fraction':.8, 'minimum_detection_coverage':.8,
            'validated':False, 'missing_tracking_is_not_disappearance':True}
        if a.learning_model:
            import hashlib
            metadata['learning_model_sha256']=hashlib.sha256(Path(a.learning_model).read_bytes()).hexdigest()
            metadata['learning_model_validated_for_length']=False
        (out / "settings.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        if a.manual_traces:
            from manual_traces import load_traces
            a._manual_data = load_traces(a.manual_traces, a.video)
            for key in a._manual_data["frames"]:
                if not 0 <= int(key) < count:
                    p.error("Manual trace frame is outside video")
            (out / "manual_traces_used.json").write_text(json.dumps(a._manual_data, ensure_ascii=False, indent=2), encoding="utf-8")
        import area_density
        a._area_data=area_density.load_annotations(a.area_annotations,a.video)
        for key in a._area_data['frames']:
            if not 0<=int(key)<count:p.error('Area outline frame is outside video')
        if a.area_only and not a._area_data.get('background_polygon'):
            p.error('Area-only analysis requires an explicitly selected background polygon')
        (out/'area_annotations_used.json').write_text(json.dumps(a._area_data,ensure_ascii=False,indent=2),encoding='utf-8')
        preview(frame, a.roi, out / "preview_frame.jpg", a.roi_polygon)
        print(json.dumps({k: metadata[k] for k in ("fps", "frame_count", "duration_sec", "width", "height")}))
        if a.preview_only:
            print(f"Preview: {out.resolve() / 'preview_frame.jpg'}")
            if a.output_prefix:
                from output_naming import finalize_result_names
                finalize_result_names(out, a.output_prefix)
            return
        if a.addition_summary_only:
            addition_summary(cap, fps, count, a, out)
            if a.output_prefix:
                from output_naming import finalize_result_names
                finalize_result_names(out, a.output_prefix)
            print(f"Output: {out.resolve()}")
            return
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        checks = out / "checks"
        checks.mkdir(exist_ok=True)
        times = np.arange(a.baseline_sec, end + 1e-8, a.interval).tolist()
        times += [a.atp_sec]
        indices = sorted(set(min(count-1, int(round(t*fps))) for t in times))
        baseline_index = min(count-1, int(round(a.baseline_sec*fps)))
        # Explicitly corrected frames within the analyzed period must appear in results.
        indices = sorted(set(indices) | {int(key) for key in getattr(a, "_manual_data", {}).get("frames", {})
                                        if int(key) >= baseline_index})
        indices=sorted(set(indices)|{int(key) for key in a._area_data['frames'] if int(key)>=baseline_index})
        from visibility_analysis import VisibilityTracker, export_visibility
        visibility = VisibilityTracker(a)
        rows, previous = [], None
        area_rows=[]
        for index in indices:
            frame, actual_index, time_s = sample_frame(cap, index/fps, fps, count)
            if a.area_only:
                empty=np.zeros((a.roi[3],a.roi[2]),np.uint8)
                measured=(np.nan,empty,empty>0,'not_requested',None,{'measurement_method':'not_requested'})
            else:
                measured = measure_frame(frame, a.roi, a, previous, actual_index)
            ar,am,ab,af=area_density.measure(frame,a.roi,a,actual_index,measured[1],measured[3],measured[5].get('measurement_method'))
            measured[5].update({k:v for k,v in ar.items() if k.startswith('mask_') or k in {'area_px2','area_source','area_status','area_calibrated','area_unit'}})
            area_rows.append(dict(ar,frame=actual_index,video_time_s=time_s,time_from_atp_s=time_s-a.atp_sec))
            save_image(checks/f'area_overlay_{actual_index:07d}.png',area_density.overlay(frame,am,ab,af,ar['area_source']))
            save_image(checks/f'area_mask_{actual_index:07d}.png',am[a.roi[1]:a.roi[1]+a.roi[3],a.roi[0]:a.roi[0]+a.roi[2]].astype(np.uint8)*255)
            if a.area_only:continue
            length, mask, skel, status, next_previous, info = visibility.apply(frame, a.roi, measured)
            if getattr(a,'_reference_detector',None):a._reference_detector.finalize_frame(actual_index,status)
            if status == 'ok':
                previous = next_previous
            overlay = measurement_overlay(frame, a.roi, skel, info, time_s, status)
            save_image(checks / f"mask_{actual_index:07d}.png", mask)
            save_image(checks / f"overlay_{actual_index:07d}.png", overlay)
            rows.append({"frame": actual_index, "video_time_s": time_s,
                         "time_from_atp_s": time_s-a.atp_sec, "length_px": length,
                         "status": status, **info})
        area_density.export(area_rows,out,baseline_index)
        if getattr(a,'_reference_detector',None):a._reference_detector.save(out)
        if a.area_only:
            if a.output_prefix:
                from output_naming import finalize_result_names
                finalize_result_names(out,a.output_prefix)
            print(f'Area/density analysis: {len(area_rows)} frames; length detection not used. Output: {out.resolve()}')
            return
        df = pd.DataFrame(rows)
        reference = df.iloc[0]
        l0 = float(reference["length_px"])
        df["contraction_percent"] = np.nan
        df["shortening_speed_px_per_s"] = np.nan
        if np.isfinite(l0) and l0 > 0:
            df["contraction_percent"] = (l0-df["length_px"]) / l0 * 100
            # Adjacent valid samples only: no velocity across a detection gap.
            df["shortening_speed_px_per_s"] = -df["length_px"].diff() / df["video_time_s"].diff()
        else:
            print("WARNING: Baseline detection failed. Contraction and velocity are blank; inspect checks and rerun.")
        if a.baseline_sec == a.atp_sec:
            print("WARNING: Reference equals ATP time, not a pre-ATP baseline. Confirm experimental interpretation.")
        if a.units_per_pixel:
            df[f"length_{a.unit}"] = df["length_px"] * a.units_per_pixel
            df[f"shortening_speed_{a.unit}_per_s"] = df["shortening_speed_px_per_s"] * a.units_per_pixel
        df["baseline_frame"] = int(reference["frame"])
        df["baseline_length_px"] = l0
        export_visibility(df, out)
        df.to_csv(out / "actomyosin_results.csv", index=False, encoding="utf-8-sig")
        fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
        for ax, column, label in zip(axes, ["length_px", "contraction_percent", "shortening_speed_px_per_s"],
                                     ["Length (px)", "Contraction (%)", "Shortening speed (px/s)"]):
            ax.plot(df["time_from_atp_s"], df[column], "o-", markersize=3)
            manual_rows = df["measurement_method"] == "manual_polyline"
            if manual_rows.any():
                ax.scatter(df.loc[manual_rows, "time_from_atp_s"], df.loc[manual_rows, column],
                           marker="s", facecolors="none", edgecolors="red", label="Manual trace", zorder=3)
                ax.legend(loc="best")
            ax.axvline(0, color="gray", linestyle="--")
            ax.set_ylabel(label)
            ax.grid(alpha=0.25)
        axes[-1].set_xlabel("Time from ATP addition (s)")
        fig.tight_layout()
        fig.savefig(out / "contraction_plot.png", dpi=160)
        plt.close(fig)
        manual_count = int((df['measurement_method'] == 'manual_polyline').sum())
        print(f"Saved {len(df)} samples; {int((df.status == 'ok').sum())} available, including {manual_count} manual traces. Review ALL overlays.")
        if "near_roi_border" in df:
            print(f"ROI border warning: {int(df['near_roi_border'].fillna(False).sum())} samples within 8 px of boundary.")
        print(f"Output: {out.resolve()}")
        addition_summary(cap, fps, count, a, out, export_contrast=False)
        if a.output_prefix:
            from output_naming import finalize_result_names
            finalize_result_names(out, a.output_prefix)
    finally:
        cap.release()
        if getattr(a,'_reference_detector',None):a._reference_detector.close()


if __name__ == "__main__":
    main()
