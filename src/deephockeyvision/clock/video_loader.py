# ffmpeg frame reader (GPU decode, scorebug crop, frame skipping).
# A copy of the recorder's own module (only imports differ, and its benchmark
# entry point is left out); a private test keeps the two identical.
import cv2
import time
import sys
import os
import subprocess
import numpy as np
import json
from deephockeyvision.clock.recording_timeline import refresh_playback_manifest, read_recording, timeline_input_at

class VideoLoader:
    def __init__(self, source, start_offset_ms=0, debug_skip_amount=None, frame_skip=60,
                 use_gpu=True, optimize_decode=True):
        if frame_skip < 1:
            raise ValueError("frame_skip must be at least 1 (1 means no frames are skipped)")
        self.original_source = source
        self.frame_skip = frame_skip
        self.use_gpu = use_gpu # Store user preference
        self.optimize_decode = optimize_decode
        self._optimized_decode_active = False
        self._frames_read_this_process = 0
        # Make a copy of the m3u8 file with VOD if it is an m3u8 file
        if source.endswith(".m3u8"):
            fixed_source = source.replace(".m3u8", "_fixed.m3u8")
            self.fix_m3u8(source, fixed_source)
            self.source = fixed_source
        else:
            self.source = source
            
        self.process = None
        self.input_source = None
        self.start_offset_ms = start_offset_ms
        self.debug_skip_amount = debug_skip_amount
        self.last_valid_pos_ms = start_offset_ms
        self.current_crop_rect = None # (x, y, w, h)
        
        self.width = 0
        self.height = 0
        self.source_width = 0
        self.source_height = 0
        self.fps = 0.0
        self.frame_size = 0
        self.frame_counter = 0
        self.codec_name = 'unknown'
        self.source_pix_fmt = 'unknown'

    def _get_video_info(self, source=None, preserve_dimensions=False):
        """Get video metadata using ffprobe."""
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,r_frame_rate,codec_name,pix_fmt',
            '-of', 'json',
            source or self.source
        ]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, check=True,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
            data = json.loads(result.stdout)
            stream = data['streams'][0]
            self.input_width = int(stream['width'])
            self.input_height = int(stream['height'])
            if not preserve_dimensions:
                self.source_width = self.input_width
                self.source_height = self.input_height
            self.width = self.source_width
            self.height = self.source_height
            self.metadata_input = source or self.source
            self.codec_name = stream.get('codec_name', 'unknown')
            self.source_pix_fmt = stream.get('pix_fmt', 'unknown')
            
            # Parse FPS (e.g., "60/1" or "30000/1001")
            interval = self.frame_skip/self.fps if self.fps else None
            num, den = map(int, stream['r_frame_rate'].split('/'))
            self.fps = num / den if den != 0 else 0
            if preserve_dimensions and interval is not None and self.fps:
                self.frame_skip=max(1,round(interval*self.fps))
            
            # NV12 is 1.5 bytes per pixel
            self.frame_size = int(self.width * self.height * 1.5)
            print(f"Video Info: {self.width}x{self.height} @ {self.fps:.2f} FPS (Codec: {self.codec_name})")
        except Exception as e:
            print(f"Error getting video info: {e}")
            sys.exit(1)

    def connect_and_start(self):
        """Initializes the connection and synchronizes time."""
        
        if self.source_width == 0:
            self._get_video_info()
        # Cropping changes output dimensions, not the source dimensions. Restore
        # them before returning to full-frame clock discovery after a lost ROI.
        self.width = self.source_width
        self.height = self.source_height
            
        # Calculate start position
        start_pos_sec = 0.0
        if self.start_offset_ms > 0:
            start_pos_sec = self.start_offset_ms / 1000.0
        elif self.debug_skip_amount:
            start_pos_sec = self.debug_skip_amount / 1000.0

        if self.source.endswith('.m3u8'):
            duration = sum(d for d, _ in read_recording(self.source)[0])
            if start_pos_sec >= duration:
                # FFmpeg may emit tail frames when seeking beyond a short HLS
                # snapshot. Those must never be labelled with future times.
                return
            
        # Update internal counter to match start time (approximate)
        self.frame_counter = int(start_pos_sec * self.fps)

        input_source, input_seek = timeline_input_at(self.source, start_pos_sec)
        if input_source is None:
            return
        self.input_source = input_source
        if input_source != self.source and input_source != getattr(self, 'metadata_input', None):
            # A failover part can change resolution, frame rate, or codec. Probe
            # only the closed snapshot; retain one image coordinate system for
            # the clock tracker and the raw-frame pipe.
            self._get_video_info(input_source, preserve_dimensions=True)
            self.frame_counter = int(start_pos_sec*self.fps)

        # Construct FFmpeg command
        # Use specific cuvid decoder if available, as it can be more reliable than generic -hwaccel cuda
        # for some driver/card combinations.
        
        input_args = ['-i', input_source]

        # On the validated 8-bit H.264 path, keep decoded frames on the GPU
        # until after select. Otherwise FFmpeg may download and convert every
        # source frame even though OCR consumes only one of each 60 frames.
        # Other codecs/pixel formats retain the established decoding path.
        self._optimized_decode_active = (
            self.optimize_decode and self.use_gpu and self.frame_skip > 1
            and self.codec_name == 'h264'
            and self.source_pix_fmt in ('yuv420p', 'nv12')
        )
        self._frames_read_this_process = 0
        
        if self.use_gpu:
            if self.codec_name == 'h264':
                input_args = ['-c:v', 'h264_cuvid', '-i', input_source]
                if self._optimized_decode_active:
                    input_args = ['-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda'] + input_args
            elif self.codec_name == 'hevc':
                input_args = ['-c:v', 'hevc_cuvid', '-i', input_source]
            else:
                # Fallback to generic hwaccel for other codecs
                input_args = ['-hwaccel', 'cuda', '-i', input_source]

        # Handle Cropping
        output_args = ['-pix_fmt', 'nv12']
        filter_chain = []
        # FFmpeg's HLS input seek can return EOF for a short, single-segment
        # switch boundary even though the requested frames exist. Decode the
        # first few seconds and trim before sampling on that bounded path.
        short_seek = input_source.endswith('.m3u8') and 0 < input_seek < 4
        if short_seek:
            filter_chain.extend([f'trim=start={input_seek:.6f}', 'setpts=PTS-STARTPTS'])

        # Add skip filter
        if self.frame_skip > 1:
            # Skip frames using select filter
            filter_chain.append(f"select='not(mod(n,{self.frame_skip}))'")

        if self._optimized_decode_active:
            filter_chain.extend(['hwdownload', 'format=nv12'])

        if (getattr(self,'input_width',self.source_width),getattr(self,'input_height',self.source_height)) != (self.source_width,self.source_height):
            filter_chain.append(f'scale={self.source_width}:{self.source_height}')

        if self.current_crop_rect:
            x, y, w, h = self.current_crop_rect
            # Align to even numbers for YUV420/NV12 compatibility
            x = x if x % 2 == 0 else x - 1
            y = y if y % 2 == 0 else y - 1
            w = w if w % 2 == 0 else w + 1
            h = h if h % 2 == 0 else h + 1
            
            # Update dimensions for reading
            self.width = w
            self.height = h
            self.frame_size = int(self.width * self.height * 3) # BGR24 size
            
            # Use crop filter and output BGR24
            # Pin conversion after sampling. Convert before cropping to retain
            # the original RGB values at chroma/border pixels. Merely writing
            # select,crop,format=bgr24 lets FFmpeg move conversion before select.
            if self._optimized_decode_active:
                filter_chain.append('format=bgr24')
            filter_chain.append(f"crop={w}:{h}:{x}:{y}")
            filter_chain.append("format=bgr24")

            output_args = ['-pix_fmt', 'bgr24']
        else:
            # Standard NV12 output
            self.frame_size = int(self.width * self.height * 1.5)

        if filter_chain:
            output_args = ['-vf', ",".join(filter_chain)] + output_args

        cmd = [
            'ffmpeg',
            '-nostdin',
            '-hide_banner',
            '-loglevel', 'error',
            '-vsync', '0',
            *([] if short_seek else ['-ss', f"{input_seek:.3f}"]),
            *input_args,
            '-f', 'rawvideo',
            *output_args,
            '-'
        ]

        try:
            self.process = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=sys.stderr,
                bufsize=self.frame_size * 2, # Double frame size buffer
                # The scheduled worker uses pythonw. Without this flag each
                # live-stream reconnect opens a console and can steal focus.
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
        except FileNotFoundError:
            print("Error: FFmpeg not found. Make sure it's installed and in PATH.")
            sys.exit(1)

    def get_frame(self, crop_rect=None):
        """Returns (valid, frame, game_timestamp)"""
        
        # Check if crop changed
        if crop_rect != self.current_crop_rect:
            print(f"Crop changed from {self.current_crop_rect} to {crop_rect}. Restarting stream...")
            self.current_crop_rect = crop_rect
            self.stop()
            # Update start offset to resume from last position
            self.start_offset_ms = self.last_valid_pos_ms
            self.connect_and_start()

        if not self.process:
            # Try to start if not running (e.g. first call)
            self.connect_and_start()
            if not self.process:
                return False, None, 0

        # Read raw bytes
        raw_frame = self.process.stdout.read(self.frame_size)
        
        if len(raw_frame) != self.frame_size:
            returncode = self.process.poll()
            if (not raw_frame and self._optimized_decode_active
                    and self._frames_read_this_process == 0 and returncode is None):
                # stdout can close just before the child exit status is visible.
                try:
                    returncode = self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            if (not raw_frame and self._optimized_decode_active
                    and self._frames_read_this_process == 0
                    and returncode not in (None, 0)):
                # Older FFmpeg/driver combinations may not support this graph.
                # Retry once using the existing path, at the same start offset.
                print('GPU sampled download failed; retrying standard decoding.')
                self.optimize_decode = False
                self.stop()
                return self.get_frame(crop_rect)
            next_ms = max(self.last_valid_pos_ms, self.frame_counter / self.fps * 1000)
            next_source, _ = timeline_input_at(self.source, next_ms / 1000)
            if next_source is not None and next_source != self.input_source:
                # A completed capture is not the end of the game. Continue in
                # the next part even during post-game indexing (no live retry).
                self.stop()
                self.start_offset_ms = next_ms
                return self.get_frame(crop_rect)
            return False, None, 0

        self._frames_read_this_process += 1

        if self.current_crop_rect:
            # Already BGR24
            frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
        else:
            # Convert NV12 to BGR using OpenCV
            # NV12 shape in OpenCV is (height * 1.5, width)
            yuv = np.frombuffer(raw_frame, dtype=np.uint8).reshape((int(self.height * 1.5), self.width))
            frame = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
        
        # Calculate timestamp
        # Note: This is an estimation based on FPS. FFmpeg pipe doesn't give per-frame timestamps easily.
        # For more precision, we'd need to parse packet data, but this is usually sufficient for playback.
        timestamp = self.frame_counter / self.fps
        self.last_valid_pos_ms = timestamp * 1000.0
        self.frame_counter += self.frame_skip

        return True, frame, timestamp

    def try_reconnect(self):
        print(f"End of stream. Waiting 5s before checking for new segments... (Last pos: {self.last_valid_pos_ms/1000.0:.2f}s)")
        self.stop()
        time.sleep(10)

        # Make a copy of the m3u8 file with VOD
        if self.original_source.endswith(".m3u8"):
            fixed_source = self.original_source.replace(".m3u8", "_fixed.m3u8")
            self.fix_m3u8(self.original_source, fixed_source)
        
        # Update start offset to resume from last position
        self.start_offset_ms = max(self.last_valid_pos_ms, self.frame_counter / self.fps * 1000)
        
        # Retry loop for opening the file
        while True:
            # Check for file staleness (graceful shutdown for clock_runner)
            if os.path.exists(self.original_source):
                try:
                    mtime = os.path.getmtime(self.original_source)
                    if time.time() - mtime > 30:
                        print(f"Source file {self.original_source} has not been updated in 30s. Assuming stream ended.")
                        return False
                except Exception as e:
                    print(f"Error checking file mtime: {e}")

            try:
                self.connect_and_start()
                # Check if process is alive
                if self.process is None or self.process.poll() is None:
                    break
            except Exception as e:
                print(f"Connection failed: {e}")
            
            print("Could not open file. Retrying in 5s...")
            time.sleep(5)
            
        return True

    def stop(self):
        """Clean shutdown."""
        if self.process:
            self.process.terminate()
            self.process.wait()
            if self.process.stdout:
                self.process.stdout.close()
            self.process = None

    @staticmethod
    def fix_m3u8(input_filename, output_filename):
        refresh_playback_manifest(input_filename)
        with open(input_filename, 'r') as file:
            lines = file.readlines()

        with open(output_filename, 'w') as file:
            for line in lines:
                # Change EVENT to VOD
                if "PLAYLIST-TYPE:EVENT" in line:
                    file.write(line.replace("EVENT", "VOD"))
                else:
                    file.write(line)
            
            # Add the end tag if it's missing
            if lines and "#EXT-X-ENDLIST" not in lines[-1]:
                file.write("\n#EXT-X-ENDLIST\n")
