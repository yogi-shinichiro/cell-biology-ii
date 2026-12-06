"""Image contrast, separately from length. This is not physical transmittance.

Track the reference centerline, rather than measuring only its bright survivors.
Lost tracking is missing data, never 100% fading. Manual traces can re-anchor
positions but their lengths are never propagated to other frames.
"""
import cv2
import json
import numpy as np


class VisibilityTracker:
    def __init__(self, args):
        self.args = args
        self.gray = self.points = None
        self.reference_count = 0
        self.reference_contrast = np.nan
        self.reference_set = False

    def _points(self, skeleton):
        y, x = np.nonzero(skeleton)
        points = np.column_stack((x, y)).astype(np.float32)
        if len(points) > 200:
            points = points[np.linspace(0, len(points)-1, 200).astype(int)]
        return points.reshape(-1, 1, 2)

    def _flow_image(self, gray):
        # Optical flow assumes brightness constancy. Normalize the thin-object
        # image for tracking only; photometry always uses the untouched pixels.
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        op = cv2.MORPH_BLACKHAT if self.args.polarity == 'dark' else cv2.MORPH_TOPHAT
        thin = cv2.morphologyEx(smooth, op,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        high = max(1., float(np.percentile(thin, 99.5)))
        return np.clip(thin.astype(np.float32)*(255./high), 0, 255).astype(np.uint8)

    def _photometry(self, gray, points, path, region):
        inner, outer = 6, 12
        yy, xx = np.mgrid[-outer:outer+1, -outer:outer+1]
        annulus = (xx*xx+yy*yy >= inner*inner) & (xx*xx+yy*yy <= outer*outer)
        excluded = cv2.dilate(path.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        contrasts, noises, foreground, background = [], [], [], []
        for px, py in points.reshape(-1, 2):
            x, y = int(round(px)), int(round(py))
            if not (outer <= x < gray.shape[1]-outer and outer <= y < gray.shape[0]-outer):
                continue
            if not region[y, x]:
                continue
            cut = gray[y-outer:y+outer+1, x-outer:x+outer+1]
            use = annulus & region[y-outer:y+outer+1, x-outer:x+outer+1]
            use &= ~excluded[y-outer:y+outer+1, x-outer:x+outer+1]
            if np.count_nonzero(use) < 30:
                continue
            bg = float(np.median(cut[use]))
            fg = float(np.median(gray[y-1:y+2, x-1:x+2]))
            noise = max(1., 1.4826*float(np.median(np.abs(cut[use].astype(float)-bg))))
            contrasts.append(bg-fg if self.args.polarity == 'dark' else fg-bg)
            noises.append(noise);foreground.append(fg);background.append(bg)
        if len(contrasts) < 8:
            return {'visibility_status': 'insufficient_background', 'photometry_points': len(contrasts)}
        contrast = np.array(contrasts);cnr = contrast/np.array(noises)
        visible = (contrast >= getattr(self.args, 'visibility_min_contrast', 3.)) & (cnr >= 2.)
        fraction = float(visible.mean())
        return {'visibility_status': 'ok' if fraction >= .7 else 'low_contrast',
                'contrast_gray': float(np.median(contrast)),
                'contrast_to_noise': float(np.median(cnr)),
                'filament_gray': float(np.median(foreground)),
                'background_gray': float(np.median(background)),
                'visible_point_fraction': fraction, 'photometry_points': len(contrast)}

    def assess(self, frame, roi, mask, skeleton, status, info):
        x, y, w, h = roi
        gray = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
        flow_gray = self._flow_image(gray)
        region = np.ones(gray.shape, bool)
        if getattr(self.args, 'roi_polygon', None):
            from roi_geometry import polygon_mask
            region = polygon_mask(roi, self.args.roi_polygon) > 0
        manual = info.get('measurement_method') == 'manual_polyline'
        guided = info.get('measurement_method')=='reference_guided_automatic' and info.get('reference_detection_accepted',False)
        result = {'visibility_status': 'reference_unavailable',
                  'visibility_method': 'tracked_reference', 'tracked_point_fraction': np.nan,
                  'contrast_remaining_percent': np.nan, 'contrast_drop_percent': np.nan}
        first = not self.reference_set
        if first:
            self.reference_set = True
        if manual and (info.get('manual_outside_roi') or info.get('manual_outside_polygon')):
            self.points = None;self.gray = flow_gray
            result['visibility_status'] = 'manual_path_outside_roi'
            return result
        if manual or guided or (first and status == 'ok'):
            self.points = self._points(skeleton)
            self.reference_count = len(self.points)
            result['visibility_method'] = 'manual_current_path' if manual else 'reference_path'
            if guided:result['visibility_method']='image_validated_automatic_path'
        elif self.points is not None and self.gray is not None and len(self.points):
            # Both directions must agree. Failed points stay lost until a manual
            # re-anchor; a bright fragment cannot silently replace the full path.
            next_points, good, _ = cv2.calcOpticalFlowPyrLK(self.gray, flow_gray, self.points, None,
                winSize=(31, 31), maxLevel=3, minEigThreshold=1e-5)
            if next_points is None or good is None:
                self.points = None
            else:
                next_points[~np.isfinite(next_points)] = 0
                back, backward, _ = cv2.calcOpticalFlowPyrLK(flow_gray, self.gray, next_points, None,
                    winSize=(31, 31), maxLevel=3, minEigThreshold=1e-5)
                if back is None or backward is None:
                    self.points = None
                else:
                    keep = (good.ravel() > 0) & (backward.ravel() > 0)
                    keep &= np.linalg.norm((back-self.points).reshape(-1, 2), axis=1) <= 1.5
                    keep &= np.linalg.norm((next_points-self.points).reshape(-1, 2), axis=1) <= getattr(self.args, 'max_move_px', 80.)
                    xy = next_points.reshape(-1, 2)
                    keep &= (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
                    self.points = next_points[keep].reshape(-1, 1, 2)
        self.gray = flow_gray
        if self.points is None or len(self.points) < 8:
            result['visibility_status'] = 'reference_unavailable' if first else 'tracking_lost'
            return result
        fraction = len(self.points)/max(1, self.reference_count)
        result['tracked_point_fraction'] = fraction
        if fraction < .8:
            result['visibility_status'] = 'tracking_lost'
            return result
        path = np.zeros(gray.shape, np.uint8)
        coords = np.rint(self.points.reshape(-1, 2)).astype(int)
        result['visibility_points_json'] = json.dumps((coords+[x, y]).tolist())
        path[coords[:, 1], coords[:, 0]] = 1
        sampled = self._photometry(gray, self.points, path | (mask > 0), region)
        result.update(sampled)
        # Photometry must still represent most of the original sampled path.
        if sampled.get('photometry_points', 0) < .8*len(self.points):
            result['visibility_status'] = 'insufficient_background'
            for key in ('contrast_gray', 'contrast_to_noise', 'visible_point_fraction', 'filament_gray', 'background_gray'):
                result.pop(key, None)
        c = result.get('contrast_gray', np.nan)
        if first and result['visibility_status'] == 'ok' and c > 0:
            self.reference_contrast = c
        if np.isfinite(c) and c >= 0 and np.isfinite(self.reference_contrast):
            result['contrast_remaining_percent'] = c/self.reference_contrast*100
            result['contrast_drop_percent'] = 100-result['contrast_remaining_percent']
        if not manual and status == 'ok':
            support = cv2.dilate((mask > 0).astype(np.uint8), np.ones((7, 7), np.uint8))
            coverage = float(support[coords[:, 1], coords[:, 0]].mean())
            result['detected_path_coverage'] = coverage
            if coverage < .8 and result['visibility_status'] == 'ok':
                result['visibility_status'] = 'incomplete_detection'
        return result

    def apply(self, frame, roi, measurement):
        length, mask, skeleton, status, previous, info = measurement
        info = dict(info)
        result = self.assess(frame, roi, mask, skeleton, status, info)
        info.update(result)
        info['length_before_visibility_check_px'] = length
        # Patch-validated geometry has independent image evidence. Annular
        # photometry can be unreliable at broad ends without invalidating that
        # geometry; keep the photometry status and never call it transparency.
        appearance_verified=(info.get('measurement_method')=='reference_guided_automatic'
                             and info.get('reference_appearance_verified',False))
        if status == 'ok' and result['visibility_status'] != 'ok' and info.get('measurement_method') != 'manual_polyline' and not appearance_verified:
            length = np.nan
            status = 'visibility_'+result['visibility_status']
            if info.get('measurement_method')=='reference_guided_automatic':info['reference_detection_accepted']=False
        return length, mask, skeleton, status, previous, info


def export_visibility(df, output):
    """Separate CSV and plot, without presenting contrast as transmittance."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pathlib import Path
    output = Path(output)
    keys = ['frame', 'video_time_s', 'time_from_atp_s', 'measurement_method',
            'visibility_status', 'visibility_method', 'contrast_gray', 'contrast_to_noise',
            'filament_gray', 'background_gray', 'visible_point_fraction', 'tracked_point_fraction',
            'photometry_points', 'detected_path_coverage', 'contrast_remaining_percent', 'contrast_drop_percent',
            'visibility_points_json']
    data = df.reindex(columns=keys)
    data.to_csv(output/'visibility_results.csv', index=False, encoding='utf-8-sig')
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    time = data['time_from_atp_s']
    if time.isna().all():
        time = data['video_time_s']
    axes[0].plot(time, data['contrast_gray'], 'o-', markersize=3)
    axes[0].set_ylabel('Local contrast (0-255 gray)')
    axes[1].plot(time, data['contrast_drop_percent'], 'o-', markersize=3)
    axes[1].set_ylabel('Contrast drop from reference (%)')
    for ax in axes:
        ax.axvline(0, color='gray', linestyle='--');ax.grid(alpha=.25)
    axes[-1].set_xlabel('Time from ATP addition (s)' if not data['time_from_atp_s'].isna().all() else 'Video time (s)')
    fig.tight_layout();fig.savefig(output/'visibility_plot.png', dpi=160);plt.close(fig)
    (output/'見えにくさの説明.txt').write_text(
        '見えにくさと収縮を分けて記録しています。\n'
        'visibility_results.csv / visibility_plot.png が見えにくさの結果です。\n'
        'contrast_gray：糸の中心付近と周囲（6～12px）の背景の明るさの差。小さいほど見えにくい指標です。\n'
        'contrast_drop_percent：(基準コントラスト－現在コントラスト)÷基準コントラスト×100。\n'
        '正はコントラスト低下、負は基準より明瞭です。物理的な透明度・透過率・分解率ではありません。\n'
        '通常解析の基準は指定した基準時刻。添加前後だけの解析は動画先頭が基準です。\n'
        '初期の中心線上の点を光学フローで追います。手動補正がある時点は、その線上を測ります。\n'
        '検出確認画像の水色の丸は、見えにくさを調べる追跡位置です。糸から外れていないか確認してください。\n'
        'tracking_lost / reference_unavailable は位置が不確かなので欠測です。消失や100％透明化と扱いません。\n'
        'low_contrast は、明るさの差が設定値以上かつ背景雑音の2倍以上の点が70％未満の状態です。\n'
        '背景の余白が不足した場合も欠測です。糸と範囲の境界には12px以上の余白を設けてください。\n'
        '追跡点80％未満・検出の被覆80％未満などでは、自動測定の長さと収縮率を欠測にします。\n'
        '手動の長さは人がなぞった測定として保持し、見えにくさの状態は別に記録します。\n'
        '閾値は試作用で未検証です。照明・ピント・液面・反射・糸の太さも数値に影響します。\n'
        '追跡の誤りや部分検出を完全には防げません。全時点の検出画像で確認してください。\n', encoding='utf-8-sig')
