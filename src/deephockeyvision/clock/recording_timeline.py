# Maps video time across a multi-file recording.
# A copy of the recorder's own module (only imports differ);
# a private test keeps the two identical.
"""One media timeline for all OBS captures of a game, including restarts."""
import math
import os
import json
from pathlib import Path
from urllib.parse import quote


TIMELINE_DIRECTORY = '.timeline'
TIMELINE_FILENAME = 'recording.m3u8'


def recording_manifests(directory):
    # OBS names captures by their start time. Modification times change as a
    # capture grows (or is repaired), and must not determine playback order.
    return sorted(p for p in Path(directory).glob('*.m3u8')
                  if not p.stem.endswith('_fixed'))


def read_recording(path):
    lines = Path(path).read_text(encoding='utf-8-sig').splitlines()
    segments = []
    duration = None
    for line in lines:
        line = line.strip()
        if line.startswith('#EXTINF:'):
            duration = float(line.split(':', 1)[1].split(',', 1)[0])
        elif line and not line.startswith('#') and duration is not None:
            segments.append((duration, line))
            duration = None
    return segments, '#EXT-X-ENDLIST' in lines


def build_timeline(directory, uri_prefix='../', encode_urls=False):
    paths = recording_manifests(directory)
    if not paths:
        raise FileNotFoundError('No m3u8 file found for this game')
    recordings = [(path, *read_recording(path)) for path in paths]
    target = max((math.ceil(duration) for _, segments, _ in recordings
                  for duration, _ in segments), default=2)
    lines = ['#EXTM3U', '#EXT-X-VERSION:3', f'#EXT-X-TARGETDURATION:{target}',
             '#EXT-X-MEDIA-SEQUENCE:0', '#EXT-X-PLAYLIST-TYPE:EVENT']
    has_segments = False
    for _, segments, _ in recordings:
        if not segments:
            continue
        if has_segments:
            # Each OBS capture resets its transport stream timestamps to zero.
            lines.append('#EXT-X-DISCONTINUITY')
        for duration, uri in segments:
            lines.extend([f'#EXTINF:{duration:.6f},',
                          uri_prefix + (quote(uri, safe='/') if encode_urls else uri)])
        has_segments = True
    status_path = Path(directory) / 'recording-status.json'
    remote_status = None
    remote_complete = True
    if (Path(directory)/'.remote-recording.json').exists() and status_path.exists():
        status = json.loads(status_path.read_text(encoding='utf-8-sig'))
        remote_status = status.get('state')
        # Final metadata can arrive before the last capture parts/segments.
        # An early ENDLIST makes HLS players stop refreshing permanently.
        expected = status.get('duration_seconds')
        received = sum(d for _,segments,_ in recordings for d,_ in segments)
        if isinstance(expected,(int,float)) and received+.05<expected:
            remote_complete = False
        final_manifest = status.get('manifest')
        if final_manifest and Path(final_manifest).name != recordings[-1][0].name:
            remote_complete = False
    # A failed OBS capture can end its individual playlist before the recorder
    # starts a replacement. Keep the viewer polling through that restart gap.
    if recordings[-1][2] and remote_status in (None, 'finished') and remote_complete:
        lines.append('#EXT-X-ENDLIST')
    return '\n'.join(lines) + '\n'


def get_playback_manifest(directory):
    """Materialize a local playlist for FFmpeg, outside OBS's manifest glob."""
    directory = Path(directory)
    content = build_timeline(directory)
    path = directory / TIMELINE_DIRECTORY / TIMELINE_FILENAME
    path.parent.mkdir(exist_ok=True)
    # Preserve source freshness so a stale/finished recording still ends OCR.
    if not path.exists() or path.read_text(encoding='utf-8') != content:
        temporary = path.with_suffix('.tmp')
        temporary.write_text(content, encoding='utf-8')
        temporary.replace(path)
        stamp = max(p.stat().st_mtime for p in recording_manifests(directory))
        os.utime(path, (stamp, stamp))
    return path


def refresh_playback_manifest(source):
    path = Path(source)
    if path.name == TIMELINE_FILENAME and path.parent.name == TIMELINE_DIRECTORY:
        get_playback_manifest(path.parent.parent)


def timeline_input_at(source, timestamp):
    """Translate a global seek to a capture-local seek for FFmpeg.

    HLS players honor DISCONTINUITY, but FFmpeg input seeking uses the reset
    transport timestamps. Seeking the joined playlist can silently hit EOF.
    """
    path = Path(source)
    if (path.parent.name != TIMELINE_DIRECTORY or
            path.name not in (TIMELINE_FILENAME, 'recording_fixed.m3u8')):
        return str(source), timestamp
    offset = 0.0
    for index, capture in enumerate(recording_manifests(path.parent.parent)):
        segments, _ = read_recording(capture)
        duration = sum(d for d, _ in segments)
        if timestamp < offset + duration:
            snapshot = path.parent / f'part-{index}-{os.getpid()}_fixed.m3u8'
            target = max(math.ceil(d) for d, _ in segments)
            lines = ['#EXTM3U', '#EXT-X-VERSION:3', f'#EXT-X-TARGETDURATION:{target}',
                     '#EXT-X-MEDIA-SEQUENCE:0', '#EXT-X-PLAYLIST-TYPE:VOD']
            for d, uri in segments:
                lines += [f'#EXTINF:{d:.6f},', '../' + uri]
            lines.append('#EXT-X-ENDLIST')
            snapshot.write_text('\n'.join(lines) + '\n', encoding='utf-8')
            return str(snapshot), timestamp - offset
        offset += duration
    return None, 0.0


def recording_offset(directory, manifest):
    """Offset in recorded media, excluding time lost while OBS was stopped."""
    offset = 0.0
    for path in recording_manifests(directory):
        if path.name == Path(manifest).name:
            return offset
        offset += sum(duration for duration, _ in read_recording(path)[0])
    return offset
