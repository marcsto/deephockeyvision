# The broadcast clock reader: PaddleOCR on the scorebug (HockeyClockExtractor).
# The recorder imports this module for live clock reading during games,
# so a change here reaches live recordings.
import cv2
import numpy as np
import re
import time
import paddle
from paddleocr import PaddleOCR
import os

# Add nvidia libraries to PATH for PaddlePaddle
venv_site = os.path.dirname(os.path.dirname(paddle.__file__)) # usually Lib/site-packages
nvidia_cudnn = os.path.join(venv_site, "nvidia", "cudnn", "bin")
nvidia_cublas = os.path.join(venv_site, "nvidia", "cublas", "bin")

if os.path.exists(nvidia_cudnn):
    os.environ["PATH"] = nvidia_cudnn + os.pathsep + os.environ["PATH"]
if os.path.exists(nvidia_cublas):
    os.environ["PATH"] = nvidia_cublas + os.pathsep + os.environ["PATH"]

DEBUG_FORCE_CPU = False
MAX_REASONABLE_CLOCK_SECONDS = 20 * 60
MIN_DISCOVERY_TEXT_AREA = 800
ADAPTIVE_MIN_DISCOVERY_TEXT_AREA = 250
DISCOVERY_LOCATION_TOLERANCE_PIXELS = 30
# Default-on adaptive scorebug tracking (horizontal strip, windowed discovery min-area,
# ad-timer/wall-clock guards). Set HOCKEYVISION_ADAPTIVE_CLOCK_OCR=0 (or adaptive=False)
# to roll back bit-identically.
DEFAULT_ADAPTIVE_CLOCK_OCR = True
_RE_AD_TIMER_TEXT = re.compile(r'\b(?:ad|ads|learn\s*more|sponsored)\b', re.IGNORECASE)


def adaptive_clock_ocr_enabled(explicit=None):
    if explicit is not None:
        return bool(explicit)
    val = os.environ.get("HOCKEYVISION_ADAPTIVE_CLOCK_OCR")
    if val is not None:
        return val.strip().lower() not in ("0", "false", "no", "off", "")
    return DEFAULT_ADAPTIVE_CLOCK_OCR


# ==========================================
# 1. HELPER CLASSES
# ==========================================
class TimeParser:
    def __init__(self):
        self.re_mmss = re.compile(r'(\d{1,2})[:;](\d{2})')
        # Strict MM:SS guard for adaptive mode: rejects 3-part wall-clock HH:MM:SS
        # (e.g. "00:30:35") and trailing extra digits (e.g. "auto:182").
        self.re_mmss_strict = re.compile(r'(?<![:\d])(\d{1,2})[:;](\d{2})(?![:\d])')
        # Tenths are displayed with exactly one decimal digit. Do not read a
        # goalie statistic such as 2.78 as a clock showing 2.7 seconds.
        self.re_ssms = re.compile(r'(?<![\d.,])(\d{1,2})[.,](\d)(?!\d)')
        # Word-boundary-safe OCR char fixes (avoid turning "auto:182" into "aut0:182").
        self._re_ocr_zero = re.compile(r'(?<![A-Za-z])[Oo](?![A-Za-z])')
        self._re_ocr_one = re.compile(r'(?<![A-Za-z])l(?![A-Za-z])')
        self._re_ocr_two = re.compile(r'(?<![A-Za-z])Z(?![A-Za-z])')

    def _clean_text(self, text, strict_boundaries=False):
        if not strict_boundaries:
            return (
                text.replace('O', '0').replace('o', '0').replace('l', '1')
                .replace('Z', '2').replace(' ', '').replace('"', '').replace("'", "")
            )
        # Keep word spaces intact so adjacent scores/periods ("MTL 0 15:37 2ND") do not
        # concatenate into fake 3-digit numbers, while still collapsing spaces around
        # clock separators ("15 : 37" -> "15:37").
        cleaned = text.replace('"', '').replace("'", "")
        for _ in range(2):
            cleaned = self._re_ocr_zero.sub('0', cleaned)
            cleaned = self._re_ocr_one.sub('1', cleaned)
            cleaned = self._re_ocr_two.sub('2', cleaned)
        cleaned = re.sub(r'\s*([:;.,])\s*', r'\1', cleaned)
        return cleaned

    def parse(self, text, *, strict_boundaries=False):
        if not text: return None
        # Clean OCR noise
        clean = self._clean_text(text, strict_boundaries=strict_boundaries)

        pattern_m = self.re_mmss_strict if strict_boundaries else self.re_mmss
        match_m = pattern_m.search(clean)
        if match_m:
            mins, secs = int(match_m.group(1)), int(match_m.group(2))
            if secs >= 60: return None
            return (mins * 60) + secs

        match_s = self.re_ssms.search(clean)
        if match_s:
            secs, tenths = int(match_s.group(1)), int(match_s.group(2))
            return secs + (tenths / 10.0)
        return None

# ==========================================
# 2. MAIN EXTRACTOR CLASS
# ==========================================
class HockeyClockExtractor:
    def __init__(self, use_gpu=True, adaptive=None):
        """
        gpu: Set to True if you have installed paddlepaddle-gpu
        adaptive: Enable adaptive scorebug-strip tracking, windowed min-area
            discovery, and countdown-verified spaced discovery. Defaults to
            adaptive_clock_ocr_enabled() (env HOCKEYVISION_ADAPTIVE_CLOCK_OCR).
        """
        final_use_gpu = use_gpu and (not DEBUG_FORCE_CPU)
        self.ocr = PaddleOCR(use_textline_orientation=False, use_doc_orientation_classify=False, use_doc_unwarping=False, text_det_thresh=0.5, lang='en')#, use_gpu=final_use_gpu)
        self.parser = TimeParser()
        self.adaptive = adaptive_clock_ocr_enabled(adaptive)
        
        # State
        self.state = "DISCOVERY" # Options: DISCOVERY, TRACKING
        self.roi = None          # (x, y, w, h)
        self.frame_counter = 0
        self.missing_tracking_frames = 0

        # Adaptive tracking / re-lock state (unused when self.adaptive is False)
        self._frame_shape = None
        self._stream_roi = None
        self._alt_roi = None
        self._active_roi = None
        self._tracked_hits_since_lock = 0
        self._current_roi_spaced_confirmed = False
        self._last_tracked_clock = None  # (timestamp, seconds_remaining)
        self._remembered_rois = []       # list of dicts: {'roi', 'alt_roi', 'frame_shape', 'inner_area', 'spaced_confirmed'}
        self._relock_pending = None      # {'roi', 'alt_roi', 'frame_shape', 'val', 'ts'}

        # Discovery Buffer
        self.discovery_buffer = []
        self._discovery_cand_buffer = []
        self.spaced_discovery_groups = []
        self.spaced_discovery_frame_shape = None

    def _is_adaptive(self):
        return bool(getattr(self, "adaptive", False))

    def _is_reasonable_game_clock_value(self, seconds_remaining):
        if seconds_remaining is None:
            return False
        return 0 <= seconds_remaining <= MAX_REASONABLE_CLOCK_SECONDS

    def _box_to_rect(self, box):
        if box is None:
            return None

        try:
            x = int(min(point[0] for point in box))
            y = int(min(point[1] for point in box))
            w = int(max(point[0] for point in box) - x)
            h = int(max(point[1] for point in box) - y)
        except (TypeError, ValueError, IndexError):
            return None

        return (x, y, w, h)

    def _pad_rect(self, rect, frame_shape, pad=10):
        x, y, w, h = rect
        h_img, w_img = frame_shape[:2]
        x = max(0, x - pad)
        y = max(0, y - pad)
        w = min(w_img - x, w + 2 * pad)
        h = min(h_img - y, h + 2 * pad)
        return (x, y, w, h)

    @staticmethod
    def _compute_stream_roi(roi, frame_shape):
        """Even-aligned horizontal scorebug strip spanning normal and PP-shifted clock X."""
        if roi is None or frame_shape is None:
            return None
        rx, ry, rw, rh = roi
        h_img, w_img = frame_shape[:2]
        left_pad = min(160, max(100, int(round(1.5 * rw))))
        right_pad = min(180, max(120, int(round(1.7 * rw))))
        y_pad = 6
        x1 = max(0, rx - left_pad)
        y1 = max(0, ry - y_pad)
        x2 = min(w_img, rx + rw + right_pad)
        y2 = min(h_img, ry + rh + y_pad)
        # Pre-align to even coordinates/dimensions to match VideoLoader's YUV420 alignment.
        x1 = x1 - (x1 % 2)
        y1 = y1 - (y1 % 2)
        w = max(2, (x2 - x1) - ((x2 - x1) % 2))
        h = max(2, (y2 - y1) - ((y2 - y1) % 2))
        if x1 + w > w_img:
            w = max(2, (w_img - x1) - ((w_img - x1) % 2))
        if y1 + h > h_img:
            h = max(2, (h_img - y1) - ((h_img - y1) % 2))
        return (x1, y1, w, h)

    def get_stream_crop_rect(self):
        """Crop rect for VideoLoader: horizontal scorebug strip when adaptive, else tight ROI."""
        if self._is_adaptive() and self.state == "TRACKING":
            stream_roi = getattr(self, "_stream_roi", None)
            if stream_roi is not None:
                return stream_roi
        return self.roi

    def _set_tracking_roi(self, roi, frame_shape=None, alt_roi=None, spaced_confirmed=False):
        self.roi = roi
        self.state = "TRACKING"
        self.discovery_buffer = []
        self._discovery_cand_buffer = []
        self._relock_pending = None
        self.missing_tracking_frames = 0
        if self._is_adaptive():
            if frame_shape is not None:
                self._frame_shape = frame_shape
            self._alt_roi = alt_roi
            self._active_roi = roi
            self._tracked_hits_since_lock = 0
            self._current_roi_spaced_confirmed = bool(spaced_confirmed)
            if self._frame_shape is not None and roi is not None:
                self._stream_roi = self._compute_stream_roi(roi, self._frame_shape)
            else:
                self._stream_roi = None

    def _remember_current_layout(self):
        if not self._is_adaptive() or self.roi is None:
            return
        spaced_confirmed = bool(getattr(self, "_current_roi_spaced_confirmed", False))
        hits = int(getattr(self, "_tracked_hits_since_lock", 0))
        if not spaced_confirmed and hits < 15:
            # Never persist brief unconfirmed locks (e.g. short commercial graphics).
            return
        rx, ry, rw, rh = self.roi
        # Estimate inner (unpadded) box area so we know if this game uses a large vs tiny scorebug.
        inner_area = max(0, rw - 20) * max(0, rh - 20)
        entry = {
            'roi': self.roi,
            'alt_roi': getattr(self, '_alt_roi', None),
            'frame_shape': getattr(self, '_frame_shape', None),
            'inner_area': inner_area,
            'spaced_confirmed': spaced_confirmed,
        }
        remembered = getattr(self, '_remembered_rois', None)
        if remembered is None:
            remembered = []
            self._remembered_rois = remembered
        # Deduplicate by primary ROI, preserving spaced_confirmed flag if previously set.
        for existing in remembered:
            if self._rects_match(existing['roi'], entry['roi'], tolerance=20):
                if existing.get('spaced_confirmed'):
                    entry['spaced_confirmed'] = True
                if entry['alt_roi'] is None and existing.get('alt_roi') is not None:
                    entry['alt_roi'] = existing['alt_roi']
        remembered[:] = [r for r in remembered if not self._rects_match(r['roi'], entry['roi'], tolerance=20)]
        remembered.insert(0, entry)
        # Keep spaced_confirmed entries pinned ahead of ad-hoc locks.
        remembered.sort(key=lambda r: (0 if r.get('spaced_confirmed') else 1))
        del remembered[2:]

    def _extract_clock_candidates(self, frame):
        results = self.ocr.predict(frame)
        items = []
        if not (results and results[0]):
            return items

        adaptive = self._is_adaptive()
        min_area = ADAPTIVE_MIN_DISCOVERY_TEXT_AREA if adaptive else MIN_DISCOVERY_TEXT_AREA
        frame_h = frame.shape[0] if frame is not None and hasattr(frame, "shape") else None

        res = results[0]
        texts = res.get('rec_texts', [])
        scores = res.get('rec_scores', [])
        boxes = res.get('dt_polys', [])

        for text, score, box in zip(texts, scores, boxes):
            if score < 0.6:
                continue

            if adaptive and _RE_AD_TIMER_TEXT.search(str(text)):
                # Reject streaming player ad badges such as "Ad 3:17 | Learn More".
                continue

            val = self.parser.parse(text, strict_boundaries=adaptive)
            if not self._is_reasonable_game_clock_value(val):
                continue

            rect = self._box_to_rect(box)
            if rect is None:
                continue

            area = rect[2] * rect[3]
            if area < min_area:
                continue

            if adaptive and frame_h:
                cy = rect[1] + rect[3] / 2.0
                # Reject streaming ad-countdown timers sitting in the bottom player chrome
                # (either split as tiny <800px boxes or merged as short "Ad 3:17 | Learn More" rows).
                if cy > 0.92 * frame_h and rect[3] <= max(28, int(round(0.028 * frame_h))):
                    continue
                if area < MIN_DISCOVERY_TEXT_AREA and cy > 0.90 * frame_h:
                    continue

            items.append({'rect': rect, 'val': val, 'score': float(score), 'text': text})

        return items

    @staticmethod
    def _rects_match(a, b, tolerance=DISCOVERY_LOCATION_TOLERANCE_PIXELS):
        ax = a[0] + (a[2] / 2)
        ay = a[1] + (a[3] / 2)
        bx = b[0] + (b[2] / 2)
        by = b[1] + (b[3] / 2)
        return (
            abs(ax - bx) <= tolerance
            and abs(ay - by) <= tolerance
            and abs(a[2] - b[2]) <= tolerance
            and abs(a[3] - b[3]) <= tolerance
        )

    @staticmethod
    def _rects_match_adaptive(a, b, tolerance=DISCOVERY_LOCATION_TOLERANCE_PIXELS):
        ax = a[0] + (a[2] / 2)
        ay = a[1] + (a[3] / 2)
        bx = b[0] + (b[2] / 2)
        by = b[1] + (b[3] / 2)
        # Keep adjacent small rows (e.g. 13px-tall schedule rows) from merging vertically.
        y_tol = min(tolerance, max(8, int(round(min(a[3], b[3]) * 0.9))))
        return (
            abs(ax - bx) <= tolerance
            and abs(ay - by) <= y_tol
            and abs(a[2] - b[2]) <= tolerance
            and abs(a[3] - b[3]) <= tolerance
        )

    def reset_spaced_discovery(self):
        self.spaced_discovery_groups = []
        self.spaced_discovery_frame_shape = None

    def reset_state(self, roi=None):
        """Reset all per-clip/per-video tracking and discovery state."""
        self.frame_counter = 0
        self.missing_tracking_frames = 0
        self._frame_shape = None
        self._stream_roi = None
        self._alt_roi = None
        self._active_roi = None
        self._tracked_hits_since_lock = 0
        self._current_roi_spaced_confirmed = False
        self._last_tracked_clock = None
        self._remembered_rois = []
        self._relock_pending = None
        self.discovery_buffer = []
        self._discovery_cand_buffer = []
        self.reset_spaced_discovery()
        if roi:
            seeded = tuple(int(v) for v in roi)
            self.roi = seeded
            self.state = "TRACKING"
            if self._is_adaptive():
                self._active_roi = seeded
        else:
            self.roi = None
            self.state = "DISCOVERY"

    def observe_spaced_discovery_frame(self, timestamp, frame):
        if self.spaced_discovery_frame_shape is None:
            self.spaced_discovery_frame_shape = frame.shape

        adaptive = self._is_adaptive()
        matcher = self._rects_match_adaptive if adaptive else self._rects_match
        seen_groups = set()

        for item in self._extract_clock_candidates(frame):
            observation = {
                'timestamp': float(timestamp),
                'rect': item['rect'],
                'val': item['val'],
                'score': item['score'],
            }

            match = None
            match_idx = None
            for idx, group in enumerate(self.spaced_discovery_groups):
                if matcher(group['rect'], item['rect']):
                    match = group
                    match_idx = idx
                    break

            if match is None:
                self.spaced_discovery_groups.append({
                    'rect': item['rect'],
                    'observations': [observation],
                })
                seen_groups.add(len(self.spaced_discovery_groups) - 1)
            else:
                if adaptive and match_idx in seen_groups:
                    continue
                match['observations'].append(observation)
                seen_groups.add(match_idx)

    @staticmethod
    def _select_spaced_observations(observations, min_spacing_seconds):
        selected = []
        for observation in sorted(observations, key=lambda obs: obs['timestamp']):
            if not selected or observation['timestamp'] - selected[-1]['timestamp'] >= min_spacing_seconds:
                selected.append(observation)
        return selected

    @staticmethod
    def _count_countdown_steps(spaced):
        steps = 0
        for prev_obs, cur_obs in zip(spaced, spaced[1:]):
            dt = cur_obs['timestamp'] - prev_obs['timestamp']
            drop = prev_obs['val'] - cur_obs['val']
            if dt > 0 and 0 < drop <= dt + 10.0:
                steps += 1
        return steps

    def confirm_spaced_discovery(
        self,
        min_clocks=3,
        min_spacing_seconds=60.0,
        min_distinct_clock_values=2,
    ):
        if self.spaced_discovery_frame_shape is None:
            return None

        adaptive = self._is_adaptive()
        confirmed = []
        for group in self.spaced_discovery_groups:
            spaced = self._select_spaced_observations(
                group['observations'],
                min_spacing_seconds,
            )
            distinct_values = {round(observation['val'], 1) for observation in spaced}
            if len(spaced) < min_clocks or len(distinct_values) < min_distinct_clock_values:
                continue

            countdown_steps = self._count_countdown_steps(spaced) if adaptive else 0
            if adaptive and countdown_steps < 1:
                # Reject wall clocks counting up and static schedule text.
                continue

            avg_score = sum(observation['score'] for observation in spaced) / len(spaced)
            confirmed.append({
                'rect': group['rect'],
                'countdown_steps': countdown_steps,
                'spaced_count': len(spaced),
                'distinct_values': len(distinct_values),
                'avg_score': avg_score,
            })

        if not confirmed:
            return None

        if adaptive:
            best = max(
                confirmed,
                key=lambda item: (
                    item['countdown_steps'],
                    item['spaced_count'],
                    item['distinct_values'],
                    item['avg_score'],
                ),
            )
        else:
            best = max(
                confirmed,
                key=lambda item: (item['spaced_count'], item['distinct_values'], item['avg_score']),
            )
        roi = self._pad_rect(best['rect'], self.spaced_discovery_frame_shape)
        self._set_tracking_roi(
            roi,
            frame_shape=self.spaced_discovery_frame_shape,
            spaced_confirmed=adaptive,
        )
        return roi

    def process_frame(self, frame, timestamp=None):
        """
        Ingests a raw frame (numpy array).
        Returns raw extracted data:
            {
                'time_seconds': float or None, (RAW)
                'confidence': float,
                'state': str,
                'roi': tuple or None
            }
        """
        self.frame_counter += 1
        
        # ---------------------------
        # STATE: DISCOVERY
        # ---------------------------
        if self.state == "DISCOVERY":
            return self._handle_discovery(frame, timestamp)

        # ---------------------------
        # STATE: TRACKING
        # ---------------------------
        elif self.state == "TRACKING":
            return self._handle_tracking(frame, timestamp)

    def _is_temporally_plausible(self, timestamp, val, max_elapsed=60.0):
        last = getattr(self, "_last_tracked_clock", None)
        if last is None or timestamp is None:
            return True
        last_ts, last_val = last
        dt = float(timestamp) - float(last_ts)
        if dt <= 0 or dt > max_elapsed:
            return True
        drop = float(last_val) - float(val)
        return -2.5 <= drop <= dt + 3.5

    def _try_remembered_relock(self, frame, timestamp, candidates):
        remembered = getattr(self, "_remembered_rois", None) or []
        if not remembered or not candidates:
            self._relock_pending = None
            return None

        best_match = None
        for entry in remembered:
            primary = entry['roi']
            alt = entry.get('alt_roi')
            px, py, pw, ph = primary
            pcx = px + pw / 2.0
            pcy = py + ph / 2.0
            for item in candidates:
                if item['score'] < 0.85:
                    continue
                rx, ry, rw, rh = item['rect']
                rcx = rx + rw / 2.0
                rcy = ry + rh / 2.0
                if abs(rcy - pcy) > max(12.0, 0.35 * ph):
                    continue
                if rw > max(100, int(round(1.5 * pw))):
                    continue
                # Match either primary, alt, or bounded same-row horizontal PP shift
                same_primary = self._rects_match(primary, item['rect'], tolerance=DISCOVERY_LOCATION_TOLERANCE_PIXELS)
                same_alt = alt is not None and self._rects_match(alt, item['rect'], tolerance=DISCOVERY_LOCATION_TOLERANCE_PIXELS)
                bounded_shift = abs(rcx - pcx) <= max(130.0, 1.55 * pw)
                if not (same_primary or same_alt or bounded_shift):
                    continue
                if best_match is None or item['score'] > best_match[1]['score']:
                    best_match = (entry, item, same_primary)

        if best_match is None:
            self._relock_pending = None
            return None

        entry, item, same_primary = best_match
        val = item['val']
        # Fast 1-frame relock if temporally consistent with recent clock; otherwise 2 consecutive frames.
        last = getattr(self, "_last_tracked_clock", None)
        recent_consistent = (
            last is not None
            and timestamp is not None
            and 0 < float(timestamp) - float(last[0]) <= 45.0
            and self._is_temporally_plausible(timestamp, val, max_elapsed=45.0)
        )
        pending = getattr(self, "_relock_pending", None)
        two_frame_consistent = (
            pending is not None
            and pending['roi'] == entry['roi']
            and -2.0 <= (pending['val'] - val) <= 5.0
        )
        if not (recent_consistent or two_frame_consistent):
            self._relock_pending = {
                'roi': entry['roi'],
                'val': val,
                'ts': timestamp,
            }
            return None

        # Re-lock immediately!
        primary_roi = entry['roi']
        alt_roi = entry.get('alt_roi')
        matched_padded = self._pad_rect(item['rect'], frame.shape)
        if not same_primary:
            alt_roi = matched_padded
        self._set_tracking_roi(
            primary_roi,
            frame_shape=frame.shape,
            alt_roi=alt_roi,
            spaced_confirmed=bool(entry.get('spaced_confirmed', False)),
        )
        if not same_primary:
            self._active_roi = alt_roi
        if timestamp is not None:
            self._last_tracked_clock = (float(timestamp), val)
        print(f"[Clock] Re-locked on remembered ROI: {self.roi} (active={self._active_roi})")
        return {
            'state': 'TRACKING',
            'raw_time_seconds': val,
            'confidence': item['score'],
            'raw_text': item.get('text', ''),
            'raw_box': item['rect'],
            'roi': self.roi,
            'stream_roi': self.get_stream_crop_rect(),
        }

    def _handle_discovery(self, frame, timestamp):
        if not self._is_adaptive():
            self.discovery_buffer.append(frame)
            
            # We need 3 samples to confirm a countdown
            if len(self.discovery_buffer) >= 3:
                found_roi = self._run_discovery_algorithm(self.discovery_buffer)
                self.discovery_buffer = [] # Clear buffer
                
                if found_roi:
                    # Add padding to the discovered ROI
                    self._set_tracking_roi(self._pad_rect(found_roi, frame.shape))
                    print(f"[Clock] Locked on ROI: {self.roi}")
                    return {
                        'state': "DISCOVERY_FOUND",
                        'roi': self.roi
                    }
                else:
                    pass

            return {'state': "DISCOVERY"}

        # Adaptive discovery: OCR each frame once, check remembered scorebug ROI
        # for immediate re-lock (including paused faceoffs), and keep a sliding
        # 3-frame candidate buffer for cold discovery / layout switches.
        cands = self._extract_clock_candidates(frame)
        relocked = self._try_remembered_relock(frame, timestamp, cands)
        if relocked is not None:
            return relocked

        cand_buf = getattr(self, "_discovery_cand_buffer", None)
        if cand_buf is None:
            cand_buf = []
            self._discovery_cand_buffer = cand_buf
        # If we already confirmed a scorebug in this game, protect cold rediscovery
        # during commercial breaks from tiny boxes or low-value ad-pod countdowns
        # far from the confirmed scorebug (while still allowing genuine mid-game
        # windowed->fullscreen layout switches where period clocks are >= 5:00).
        remembered = getattr(self, "_remembered_rois", None) or []
        has_large_remembered = any(r.get('inner_area', 0) >= MIN_DISCOVERY_TEXT_AREA for r in remembered)
        spaced_anchors = [r for r in remembered if r.get('spaced_confirmed')]
        frame_h = frame.shape[0] if frame is not None and hasattr(frame, "shape") else None
        cold_cands = []
        for c in cands:
            rect = c['rect']
            if has_large_remembered and rect[2] * rect[3] < MIN_DISCOVERY_TEXT_AREA:
                continue
            if spaced_anchors:
                near_anchor = any(
                    self._rects_match(a['roi'], rect, tolerance=160)
                    for a in spaced_anchors
                )
                if not near_anchor:
                    if frame_h and (rect[1] + rect[3] / 2.0) > 0.85 * frame_h:
                        continue
                    if c['val'] < 300:
                        continue
            cold_cands.append(c)
        cand_buf.append(cold_cands)
        if len(cand_buf) >= 3:
            found_roi = self._match_discovery_candidates(cand_buf)
            if found_roi:
                self._set_tracking_roi(self._pad_rect(found_roi, frame.shape), frame_shape=frame.shape)
                print(f"[Clock] Locked on ROI: {self.roi}")
                return {
                    'state': "DISCOVERY_FOUND",
                    'roi': self.roi,
                    'stream_roi': self.get_stream_crop_rect(),
                }
            # Slide window by 1 instead of discarding all 3 frames
            del cand_buf[:-2]

        return {'state': "DISCOVERY", 'stream_roi': None}

    def _ocr_tight_crop(self, crop, crop_offset_x, crop_offset_y, *, strict_boundaries=False, upscale_small=False):
        if crop is None or crop.size == 0:
            return None, 0.0, "", None

        scale = 1
        work = crop
        if upscale_small and crop.shape[0] < 36:
            scale = 2
            work = cv2.resize(crop, (crop.shape[1] * 2, crop.shape[0] * 2), interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = cv2.bitwise_not(thresh)
        thresh_3ch = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

        results = self.ocr.predict(thresh_3ch)

        secs_remaining = None
        score = 0.0
        text = ""
        raw_box = None

        if results and results[0]:
            res = results[0]
            rec_texts = res.get('rec_texts', [])
            rec_scores = res.get('rec_scores', [])
            boxes = res.get('dt_polys', [])

            if len(rec_texts) > 0:
                text = rec_texts[0]
                score = rec_scores[0] if len(rec_scores) > 0 else 0.0

                for i, cand_text in enumerate(rec_texts):
                    cand_score = rec_scores[i] if i < len(rec_scores) else 0.0
                    if cand_score < 0.6:
                        continue
                    parsed = self.parser.parse(cand_text, strict_boundaries=strict_boundaries)
                    if not self._is_reasonable_game_clock_value(parsed):
                        continue
                    text = cand_text
                    score = cand_score
                    secs_remaining = parsed
                    box_rect = self._box_to_rect(boxes[i]) if i < len(boxes) else None
                    if box_rect is not None:
                        raw_box = (
                            crop_offset_x + int(round(box_rect[0] / scale)),
                            crop_offset_y + int(round(box_rect[1] / scale)),
                            int(round(box_rect[2] / scale)),
                            int(round(box_rect[3] / scale)),
                        )
                    break

        return secs_remaining, score, text, raw_box

    def _slice_roi_from_frame(self, frame, target_roi, frame_x0, frame_y0):
        h_img, w_img = frame.shape[:2]
        tx, ty, tw, th = target_roi
        lx1 = tx - frame_x0
        ly1 = ty - frame_y0
        lx2 = lx1 + tw
        ly2 = ly1 + th
        if lx1 < 0 or ly1 < 0 or lx2 > w_img or ly2 > h_img:
            # Clamp if partially overlapping
            lx1 = max(0, lx1)
            ly1 = max(0, ly1)
            lx2 = min(w_img, lx2)
            ly2 = min(h_img, ly2)
        if lx2 - lx1 < 8 or ly2 - ly1 < 8:
            return None, 0, 0
        return frame[ly1:ly2, lx1:lx2], frame_x0 + lx1, frame_y0 + ly1

    def _probe_horizontal_strip(self, frame, frame_x0, frame_y0, timestamp):
        """Search the same scorebug Y-row for a horizontally shifted game clock (e.g. Sportsnet PP)."""
        h_img, w_img = frame.shape[:2]
        rx, ry, rw, rh = self.roi
        full_shape = getattr(self, "_frame_shape", None) or (frame_y0 + h_img, frame_x0 + w_img, 3)
        strip_rect = self._compute_stream_roi(self.roi, full_shape)
        if strip_rect is None:
            return None
        strip_crop, sx0, sy0 = self._slice_roi_from_frame(frame, strip_rect, frame_x0, frame_y0)
        if strip_crop is None:
            return None

        scale = 1
        work = strip_crop
        if strip_crop.shape[0] < 44:
            scale = 2
            work = cv2.resize(strip_crop, (strip_crop.shape[1] * 2, strip_crop.shape[0] * 2), interpolation=cv2.INTER_CUBIC)

        results = self.ocr.predict(work)
        if not (results and results[0]):
            return None

        res = results[0]
        rec_texts = res.get('rec_texts', [])
        rec_scores = res.get('rec_scores', [])
        boxes = res.get('dt_polys', [])

        primary_cx = rx + rw / 2.0
        primary_cy = ry + rh / 2.0
        max_dx = max(130.0, 1.55 * rw)
        max_dy = max(12.0, 0.35 * rh)
        max_bw = max(100, int(round(1.5 * rw)))

        candidates = []
        for i, cand_text in enumerate(rec_texts):
            cand_score = float(rec_scores[i]) if i < len(rec_scores) else 0.0
            if cand_score < 0.7:
                continue
            parsed = self.parser.parse(cand_text, strict_boundaries=True)
            if not self._is_reasonable_game_clock_value(parsed):
                continue
            box_rect = self._box_to_rect(boxes[i]) if i < len(boxes) else None
            if box_rect is None:
                continue
            bx = sx0 + int(round(box_rect[0] / scale))
            by = sy0 + int(round(box_rect[1] / scale))
            bw = max(1, int(round(box_rect[2] / scale)))
            bh = max(1, int(round(box_rect[3] / scale)))
            if bw * bh < ADAPTIVE_MIN_DISCOVERY_TEXT_AREA or bw > max_bw:
                continue
            cx = bx + bw / 2.0
            cy = by + bh / 2.0
            if abs(cy - primary_cy) > max_dy or abs(cx - primary_cx) > max_dx:
                continue
            if not self._is_temporally_plausible(timestamp, parsed, max_elapsed=60.0):
                continue
            candidates.append({
                'val': parsed,
                'score': cand_score,
                'text': cand_text,
                'abs_rect': (bx, by, bw, bh),
                'dx': abs(cx - primary_cx),
            })

        if not candidates:
            return None

        # Prefer temporally closest to last clock (or highest score / closest X).
        last = getattr(self, "_last_tracked_clock", None)
        if last is not None and timestamp is not None and 0 < float(timestamp) - float(last[0]) <= 60.0:
            expected_val = max(0.0, float(last[1]) - (float(timestamp) - float(last[0])))
            best = min(candidates, key=lambda c: (abs(c['val'] - expected_val), -c['score'], c['dx']))
        else:
            best = max(candidates, key=lambda c: (c['val'], c['score'], -c['dx']))

        shifted_roi = self._pad_rect(best['abs_rect'], full_shape)
        if not self._rects_match(shifted_roi, self.roi, tolerance=12):
            self._alt_roi = shifted_roi
            self._active_roi = shifted_roi
        else:
            self._active_roi = self.roi
        return best['val'], best['score'], best['text'], best['abs_rect']

    def _handle_tracking(self, frame, timestamp):
        # 1. Crop & Preprocess
        h_img, w_img = frame.shape[:2]
        rx, ry, rw, rh = self.roi

        if not self._is_adaptive():
            crop_offset_x = 0
            crop_offset_y = 0
            if abs(w_img - rw) < 10 and abs(h_img - rh) < 10:
                crop = frame
                crop_offset_x = rx
                crop_offset_y = ry
            else:
                x1 = max(0, rx)
                y1 = max(0, ry)
                x2 = min(w_img, rx + rw)
                y2 = min(h_img, ry + rh)
                crop = frame[y1:y2, x1:x2]
                crop_offset_x = x1
                crop_offset_y = y1

            secs_remaining, score, text, raw_box = self._ocr_tight_crop(
                crop, crop_offset_x, crop_offset_y, strict_boundaries=False, upscale_small=False
            )

            self.missing_tracking_frames = self.missing_tracking_frames + 1 if secs_remaining is None else 0
            if self.missing_tracking_frames >= 15:
                # The scorebug can disappear for ads or move between periods.
                # Release the crop so the next decoded frame covers the whole video.
                self.state = 'DISCOVERY'
                self.roi = None
                self.discovery_buffer = []
                return {'state': 'DISCOVERY', 'roi': None}

            return {
                'state': 'TRACKING',
                'raw_time_seconds': secs_remaining,
                'confidence': score,
                'raw_text': text,
                'raw_box': raw_box,
                'roi': self.roi
            }

        # --- Adaptive tracking path ---
        stream_roi = getattr(self, "_stream_roi", None)
        is_tight_crop = abs(w_img - rw) < 10 and abs(h_img - rh) < 10
        is_stream_crop = (
            stream_roi is not None
            and abs(w_img - stream_roi[2]) < 10
            and abs(h_img - stream_roi[3]) < 10
        )
        if is_stream_crop:
            frame_x0, frame_y0 = stream_roi[0], stream_roi[1]
        elif is_tight_crop:
            frame_x0, frame_y0 = rx, ry
        else:
            frame_x0, frame_y0 = 0, 0
            if getattr(self, "_frame_shape", None) is None:
                self._frame_shape = frame.shape
                self._stream_roi = self._compute_stream_roi(self.roi, frame.shape)

        # Tier 1: fast path on currently active ROI (zero extra OCR calls on normal frames)
        active_roi = getattr(self, "_active_roi", None) or self.roi
        if is_tight_crop:
            active_crop, off_x, off_y = frame, rx, ry
        else:
            active_crop, off_x, off_y = self._slice_roi_from_frame(frame, active_roi, frame_x0, frame_y0)

        secs_remaining, score, text, raw_box = self._ocr_tight_crop(
            active_crop, off_x, off_y, strict_boundaries=True, upscale_small=True
        )

        # Tier 2: on miss, immediately check the paired primary/alt ROI if inside frame
        alt_roi = getattr(self, "_alt_roi", None)
        if secs_remaining is None and not is_tight_crop and alt_roi is not None:
            other_roi = self.roi if active_roi != self.roi else alt_roi
            other_crop, o_x, o_y = self._slice_roi_from_frame(frame, other_roi, frame_x0, frame_y0)
            o_secs, o_score, o_text, o_box = self._ocr_tight_crop(
                other_crop, o_x, o_y, strict_boundaries=True, upscale_small=True
            )
            if o_secs is not None and self._is_temporally_plausible(timestamp, o_secs, max_elapsed=60.0):
                secs_remaining, score, text, raw_box = o_secs, o_score, o_text, o_box
                self._active_roi = other_roi

        # Tier 3: on miss #0 (immediate PP shift recovery) and every 3rd miss thereafter,
        # probe the horizontal scorebug band along the exact same Y-row.
        if (
            secs_remaining is None
            and not is_tight_crop
            and self.missing_tracking_frames in (0, 3, 6, 9, 12)
        ):
            probed = self._probe_horizontal_strip(frame, frame_x0, frame_y0, timestamp)
            if probed is not None:
                secs_remaining, score, text, raw_box = probed

        if secs_remaining is not None:
            self.missing_tracking_frames = 0
            self._tracked_hits_since_lock = int(getattr(self, "_tracked_hits_since_lock", 0)) + 1
            if timestamp is not None:
                self._last_tracked_clock = (float(timestamp), float(secs_remaining))
        else:
            self.missing_tracking_frames += 1

        if self.missing_tracking_frames >= 15:
            self._remember_current_layout()
            self.state = 'DISCOVERY'
            self.roi = None
            self._stream_roi = None
            self._alt_roi = None
            self._active_roi = None
            self.discovery_buffer = []
            self._discovery_cand_buffer = []
            return {'state': 'DISCOVERY', 'roi': None, 'stream_roi': None}

        return {
            'state': 'TRACKING',
            'raw_time_seconds': secs_remaining,
            'confidence': score,
            'raw_text': text,
            'raw_box': raw_box,
            'roi': self.roi,
            'stream_roi': self.get_stream_crop_rect(),
        }

    def _match_discovery_candidates(self, frame_data):
        if not frame_data or not frame_data[0]:
            return None

        # 2. Find matches across frames
        candidates = []
        for item in frame_data[0]:
            history = [item['val']]
            rect = item['rect']
            cx, cy = rect[0], rect[1]

            for i in range(1, len(frame_data)):
                match = None
                for next_item in frame_data[i]:
                    nx, ny = next_item['rect'][0], next_item['rect'][1]
                    # Tolerance: 20 pixels
                    if abs(nx - cx) < 20 and abs(ny - cy) < 20:
                        match = next_item
                        break
                if match: history.append(match['val'])
            
            # 3. Check Sequence (Must have data for all frames)
            if len(history) == len(frame_data):
                # Calculate deltas (Previous - Current)
                deltas = [history[i] - history[i+1] for i in range(len(history)-1)]
                # Valid if deltas are positive (counting down) or roughly zero (paused)
                if all(-0.5 <= d < 5.0 for d in deltas) and any(d > 0.05 for d in deltas):
                    candidates.append({'rect': rect, 'val': history[0]})

        if not candidates:
            return None
        
        # Return candidate with highest start time
        best = max(candidates, key=lambda x: x['val'])
        return best['rect']

    def _run_discovery_algorithm(self, frames):
        """
        Internal: Finds the text box that is counting down with highest value.
        """
        # 1. OCR all frames
        frame_data = []
        for f in frames:
            frame_data.append(self._extract_clock_candidates(f))

        return self._match_discovery_candidates(frame_data)
    
def check_gpu():
    if DEBUG_FORCE_CPU:
        print("WARNING: DEBUG_FORCE_CPU is enabled. Using CPU.")
        return

    import paddle
    device = paddle.get_device()
    print(f"Current Device: {device}")
    
    if "gpu" not in device:
        raise "WARNING: Not using GPU!"
    else:
        print("SUCCESS: Using GPU!")

if __name__ == "__main__":
    check_gpu()
    test_img = cv2.imread("testdata/testimage.png")
    extractor = HockeyClockExtractor()
    for i in range(4):
        result = extractor.process_frame(test_img, i * 1000)
        print(result)
    # Expect the raw text to be '19:21'
    if result['raw_text'] != '19:21':
        raise Exception("Test failed: Expected '19:21', got '" + result['raw_text'] + "'")
