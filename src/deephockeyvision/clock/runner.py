# The clock-reading loop. The database, the CSV folder and the game-over check
# are arguments, and paddle is imported when a run starts.
# Command: python -m deephockeyvision.clock.runner <video> --db game_data.db (post-game mode).
from pathlib import Path
from contextlib import closing
import sqlite3
import cv2
import json
from pathlib import Path
import time
import sys
import csv
import os
import subprocess
import numpy as np

from deephockeyvision.clock.database import create_clock_sync_table, log_clock_point, fill_missing_timestamps, get_latest_video_timestamp
from deephockeyvision.clock.cleaner import ClockCleaner
from deephockeyvision.clock.game_time import time_in_sec_from_start
from deephockeyvision.clock.video_loader import VideoLoader
from deephockeyvision.clock.recording_timeline import timeline_input_at
from deephockeyvision.video.recording_preflight import emit_recording_warnings

# Process frames of a hockey game and creates a game clock annotation file so we can sync the video's timestamps with the game clock.
# This is the runner loop for this (the entry point).

# Debug settings
DEBUG_SKIP_AMOUNT = None #594 * 1000
DEBUG_VISUALIZATION = False
CLOCK_DETECTIONS_FIELDNAMES = [
    "video_time",
    "clock_minutes",
    "clock_seconds",
    "ocr_confidence",
    "ocr_box_x",
    "ocr_box_y",
    "ocr_box_width",
    "ocr_box_height",
]
POST_GAME_DISCOVERY_MIN_CLOCKS = 3
POST_GAME_DISCOVERY_MIN_SPACING_SECONDS = 60.0
POST_GAME_DISCOVERY_SCAN_STEP_SECONDS = 60.0
POST_GAME_DISCOVERY_MAX_SCAN_SECONDS = 45 * 60.0


def restore_clock_cleaner(conn, start_period=1, game_id=None, allow_mid_period_start=False):
    # Fresh captures confirm a sustained sequence before seeding the clock,
    # including when the opening was missed. Explicit partial captures and
    # existing indexes retain their supplied starting period.
    cleaner = ClockCleaner(restrict_first_timestamp=not (allow_mid_period_start or start_period > 1),
                           start_period=start_period)
    if get_latest_video_timestamp(conn) is not None:
        timestamp, period, game_seconds = conn.execute(
            'SELECT videoTimestamp, period, secondsFromStart FROM clock_sync '
            'ORDER BY videoTimestamp DESC LIMIT 1').fetchone()
        # Keep period-transition history across worker/recording restarts.
        clock = max(0, time_in_sec_from_start(period, 0, game_id) - game_seconds)
        cleaner.period_tracker.current_period = period
        cleaner.period_tracker.last_stable_game_clock = clock
        cleaner.last_valid_game_clock = clock
        cleaner.last_valid_video_time = timestamp
        cleaner.last_video_time = timestamp
    return cleaner


def ensure_clock_detections_csv_schema(csv_path):
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, 'w', newline='', encoding='utf-8') as csv_file:
            csv.DictWriter(csv_file, fieldnames=CLOCK_DETECTIONS_FIELDNAMES).writeheader()
        return

    with open(csv_path, 'r', newline='', encoding='utf-8') as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames == CLOCK_DETECTIONS_FIELDNAMES:
            return
        rows = list(reader)

    with open(csv_path, 'w', newline='', encoding='utf-8') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CLOCK_DETECTIONS_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CLOCK_DETECTIONS_FIELDNAMES})


def build_clock_detection_row(timestamp, raw_secs, raw_score, raw_box):
    mins = int(raw_secs // 60)
    secs = raw_secs % 60
    row = {
        "video_time": f"{timestamp:.3f}",
        "clock_minutes": mins,
        "clock_seconds": f"{secs:.2f}",
        "ocr_confidence": f"{raw_score:.2f}",
        "ocr_box_x": "",
        "ocr_box_y": "",
        "ocr_box_width": "",
        "ocr_box_height": "",
    }

    if raw_box is not None:
        row["ocr_box_x"] = raw_box[0]
        row["ocr_box_y"] = raw_box[1]
        row["ocr_box_width"] = raw_box[2]
        row["ocr_box_height"] = raw_box[3]

    return row


def get_seekable_source(source):
    if not source.endswith(".m3u8"):
        return source

    fixed_source = source.replace(".m3u8", "_fixed.m3u8")
    VideoLoader.fix_m3u8(source, fixed_source)
    return fixed_source


def get_video_duration_seconds(source):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        source,
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, check=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        return float(result.stdout.strip())
    except (subprocess.CalledProcessError, ValueError) as exc:
        print(f"Post-game discovery: could not read video duration: {exc}")
        return None


def build_post_game_discovery_offsets(
    duration_seconds,
    start_offset_seconds=0.0,
    sample_spacing_seconds=POST_GAME_DISCOVERY_SCAN_STEP_SECONDS,
    max_scan_seconds=POST_GAME_DISCOVERY_MAX_SCAN_SECONDS,
):
    if duration_seconds is None or duration_seconds <= 0:
        return []

    start = max(0.0, float(start_offset_seconds))
    if start >= duration_seconds:
        return []

    scan_end = min(duration_seconds - 0.5, start + max_scan_seconds)
    offsets = []
    current = start
    while current <= scan_end:
        offsets.append(current)
        current += sample_spacing_seconds
    return offsets


def read_video_frame_at(source, timestamp):
    source, timestamp = timeline_input_at(source, timestamp)
    if source is None:
        return None
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{timestamp:.3f}",
        "-i",
        source,
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, check=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    except subprocess.CalledProcessError:
        return None

    if not result.stdout:
        return None

    data = np.frombuffer(result.stdout, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def prime_post_game_clock_discovery(source, extractor, start_offset_seconds=0.0):
    seekable_source = get_seekable_source(source)
    duration = get_video_duration_seconds(seekable_source)
    offsets = build_post_game_discovery_offsets(
        duration,
        start_offset_seconds=start_offset_seconds,
    )
    if not offsets:
        print("Post-game discovery: no seek offsets available; using live-style discovery.")
        return None

    print(
        "Post-game discovery: scanning "
        f"{len(offsets)} frame(s), {POST_GAME_DISCOVERY_SCAN_STEP_SECONDS:.0f}s apart, "
        "to confirm clock ROI before processing."
    )
    extractor.reset_spaced_discovery()

    sampled_frames = 0
    for offset in offsets:
        frame = read_video_frame_at(seekable_source, offset)
        if frame is None:
            continue
        sampled_frames += 1
        extractor.observe_spaced_discovery_frame(offset, frame)

    roi = extractor.confirm_spaced_discovery(
        min_clocks=POST_GAME_DISCOVERY_MIN_CLOCKS,
        min_spacing_seconds=POST_GAME_DISCOVERY_MIN_SPACING_SECONDS,
    )
    if roi is None:
        print(
            "Post-game discovery: no clock ROI was confirmed "
            f"from {sampled_frames} sampled frame(s); using live-style discovery."
        )
        return None

    print(f"Post-game discovery: confirmed clock ROI {roi}.")
    return roi


def process_video(source, game_id, post_game_mode=False, use_gpu=True, start_period=1,
                  ocr_use_gpu=True, follow_recording=False, start_offset_seconds=0,
                  optimize_decode=True, max_sample_fps=0, progress_path=None,
                  allow_mid_period_start=False, *, db_path, output_dir, is_game_over=None, save_progress=None):
    """Read the broadcast clock of ``source`` into ``db_path``'s clock_sync table.

    ``output_dir`` receives clock_detections.csv (the raw reads). Outside
    post-game mode the run follows a growing recording until
    ``is_game_over()`` says the game ended (the recorder asks the NHL feed).
    """
    from deephockeyvision.clock.ocr import HockeyClockExtractor  # paddle: the optional clock extra
    if max_sample_fps < 0:
        raise ValueError('max_sample_fps cannot be negative')
    # Check for existing progress
    start_offset = start_offset_seconds * 1000.0
    with closing(sqlite3.connect(db_path)) as conn:
        cleaner = restore_clock_cleaner(conn, start_period, game_id, allow_mid_period_start)
        last_ts = get_latest_video_timestamp(conn)
        if last_ts and last_ts > 0:
            print(f"Found existing clock data. Last timestamp: {last_ts:.2f}s")
            start_offset = max(start_offset, last_ts * 1000.0) # Convert to ms
            print(f"Resuming processing from {last_ts:.2f}s")

    raw_secs = None
    extractor = HockeyClockExtractor(use_gpu=ocr_use_gpu)
    
    # FPS Tracking
    fps_start_time = time.time()
    fps_frame_count = 0
    
    roi = None
    stream_roi = None
    if post_game_mode:
        roi = prime_post_game_clock_discovery(
            source,
            extractor,
            start_offset_seconds=start_offset / 1000.0,
        )
        if roi is not None:
            candidate_stream_roi = (
                extractor.get_stream_crop_rect()
                if hasattr(extractor, "get_stream_crop_rect")
                else roi
            )
            stream_roi = candidate_stream_roi if isinstance(candidate_stream_roi, tuple) else roi

    stream = VideoLoader(source, start_offset_ms=start_offset, debug_skip_amount=DEBUG_SKIP_AMOUNT,
                         frame_skip=60, use_gpu=use_gpu, optimize_decode=optimize_decode)
    if stream_roi is not None:
        stream.current_crop_rect = stream_roi
    stream.connect_and_start()

    print(f"Processing file. Press 'q' to quit.")

    last_post_process = time.time()
    last_inference = 0.0
    
    csv_path = os.path.join(output_dir, "clock_detections.csv")
    ensure_clock_detections_csv_schema(csv_path)
    with (open(csv_path, 'a', newline='', encoding='utf-8') as csv_file,
          closing(sqlite3.connect(db_path)) as conn, conn):
        csv_writer = csv.DictWriter(csv_file, fieldnames=CLOCK_DETECTIONS_FIELDNAMES)

        cursor = conn.cursor()
        create_clock_sync_table(conn, cursor)
        try:
            while True:
                # 2. Get Frame & Unified Timestamp
                valid, frame, timestamp = stream.get_frame(crop_rect=stream_roi)
                
                if not valid:
                    if post_game_mode:
                        print("End of stream/file (Post-Game Mode).")
                        break

                    if not follow_recording and is_game_over is not None and is_game_over():
                        print("Game over detected from JSON data.")
                        break
                    if stream.try_reconnect():
                        continue
                    else:
                        print("End of stream/file.")
                        break

                # FPS Calculation
                fps_frame_count += 1
                if time.time() - fps_start_time >= 1.0:
                    fps = fps_frame_count / (time.time() - fps_start_time)
                    print(f"FPS: {fps:.2f}")
                    fps_frame_count = 0
                    fps_start_time = time.time()

                # Extract game clock
                if max_sample_fps:
                    time.sleep(max(0, 1 / max_sample_fps - (time.monotonic() - last_inference)))
                last_inference = time.monotonic()
                ocr_result = extractor.process_frame(frame, timestamp)
                
                # Update ROI if found (or lost)
                if ocr_result:
                    roi = ocr_result.get('roi') # Can be None if lost
                    stream_roi = ocr_result.get('stream_roi', roi)

                # Get Raw Data
                raw_secs = None
                raw_score = 0.0
                raw_box = None
                if ocr_result and ocr_result.get('state') == 'TRACKING':
                    raw_secs = ocr_result.get('raw_time_seconds')
                    raw_score = ocr_result.get('confidence', 0.0)
                    raw_box = ocr_result.get('raw_box')

                # Cleaning Phase
                clean_result = cleaner.process(timestamp, raw_secs)

                # Log to CSV (Raw)
                if raw_secs is not None:
                    csv_writer.writerow(build_clock_detection_row(timestamp, raw_secs, raw_score, raw_box))
                    csv_file.flush()

                # Log to DB and Console (Clean)
                if clean_result['valid']:
                    timestamp_str = f"{int(timestamp // 60)}:{int(timestamp % 60):02d}"
                    clock_mins = int(clean_result['game_clock_seconds'] // 60)
                    clock_secs = int(clean_result['game_clock_seconds'] % 60)
                    print(f"[{timestamp_str}] [P{clean_result['period']}]  {clock_mins}:{clock_secs:02d} ({clean_result['game_clock_seconds']:.1f}s)")
                    
                    # Log to database
                    for point_time, point_clock in clean_result.get('recovered_readings', []):
                        log_clock_point(conn, point_time, clean_result['period'], point_clock, game_id)
                    log_clock_point(conn, timestamp, clean_result['period'], clean_result['game_clock_seconds'], game_id)
                    
                    # Post-process every minute
                    if time.time() - last_post_process > 60:
                        fill_missing_timestamps(conn)
                        last_post_process = time.time()
                if progress_path:
                    (save_progress or _save_json)(progress_path, {'video_time_s': timestamp, 'wall_time': time.time(),
                                             'state': ocr_result.get('state') if ocr_result else None})
                
                
                # Visualization (Optional - Remove for max performance)
                # Draw timestamp on the video for debugging
                if DEBUG_VISUALIZATION:
                    # Note: frame is now cropped, so we can't draw on the full frame easily
                    # Just show the cropped frame
                    cv2.putText(frame, f"Time: {timestamp:.2f}s", (5, 15), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    
                    cv2.imshow('Hockey Analyzer', frame)

                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

        except KeyboardInterrupt:
            pass
        finally:
            # A sudden-death winner can end a valid overtime before the clock
            # has enough visible countdown to confirm it in the live cleaner.
            try:
                feed = json.loads((Path(output_dir) / 'play-by-play.json').read_text(encoding='utf-8-sig'))
            except (OSError, ValueError):
                feed = {}
            if isinstance(feed, dict):
                for point_time, point_clock in cleaner.confirm_sudden_death(feed, game_id):
                    log_clock_point(conn, point_time, 4, point_clock, game_id)
            fill_missing_timestamps(conn)
            
            stream.stop()
            cv2.destroyAllWindows()

def _save_json(path, payload):
    import json
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)


def nvidia_decode_available() -> bool:
    """Can ffmpeg decode on an NVIDIA GPU here? (an NVIDIA driver and ffmpeg's cuvid decoders)"""
    import shutil
    if not shutil.which("nvidia-smi") or not shutil.which("ffmpeg"):
        return False
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-decoders"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return "h264_cuvid" in out.stdout


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Read a recording's broadcast game clock into game_data.db (clock_sync).")
    parser.add_argument("video", help="the recording (a video file or an .m3u8 playlist)")
    parser.add_argument("--db", required=True, help="the game's SQLite database; clock_sync is created or resumed")
    parser.add_argument("--game-id", default="", help="NHL game id (sets the overtime length); optional")
    parser.add_argument("--output-dir", help="where clock_detections.csv goes (default: beside --db)")
    parser.add_argument('--start-offset-seconds', type=float, default=0, help='Begin OCR at this video offset (for repairing an index)')
    parser.add_argument("--no-gpu", action="store_true",
                        help="Decode on the CPU (the default when there is no NVIDIA GPU decoder)")
    parser.add_argument("--no-decode-optimization", action="store_true",
                        help="Use the previous GPU download/conversion path for troubleshooting")
    parser.add_argument("--no-ocr-gpu", action="store_true", help="Disable GPU usage for OCR")
    parser.add_argument("--start-period", type=int, default=1, help="The starting period (default: 1)")
    parser.add_argument('--allow-mid-period-start', action='store_true',
                        help='Trust the first clock reading in a known partial recording')
    args = parser.parse_args(argv)
    emit_recording_warnings(args.video, prefix="[clock]")
    output_dir = args.output_dir or os.path.dirname(os.path.abspath(args.db))
    use_gpu = not args.no_gpu and nvidia_decode_available()
    process_video(args.video, args.game_id or None, post_game_mode=True, use_gpu=use_gpu,
                  start_period=args.start_period, ocr_use_gpu=not args.no_ocr_gpu,
                  start_offset_seconds=args.start_offset_seconds,
                  optimize_decode=not args.no_decode_optimization,
                  allow_mid_period_start=args.allow_mid_period_start,
                  db_path=args.db, output_dir=output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
