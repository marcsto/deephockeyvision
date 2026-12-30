# Turns raw clock reads into a consistent period/clock stream.
# The recorder imports this module for live clock reading during games,
# so a change here reaches live recordings.
"""Validate raw clock sequences and confirm starts/resets before publishing them.

video_time increases through the recording; game_clock counts down within a
period. Confirmed candidates return their original observations for backfilling.
A clock alone cannot identify the initial period of a partial recording.
"""
import math

from deephockeyvision.clock.game_time import clock_str_to_seconds

MAX_ABSOLUTE_CLOCK_SECONDS = 20 * 60
RECOVERY_MIN_BREAK_SECONDS = 5 * 60.0
RECOVERY_MIN_SPAN_SECONDS = 30.0
RECOVERY_MIN_COUNTDOWN_SECONDS = 15.0
RECOVERY_MIN_READINGS = 8
RECOVERY_MAX_SAMPLE_GAP_SECONDS = 15.0
# Keep a coherent prefix across sparse OCR, but require a dense suffix to confirm.
RECOVERY_MAX_PREFIX_GAP_SECONDS = 120.0
RECOVERY_MAX_SPAN_SECONDS = 300.0
RECOVERY_MAX_READINGS = 512
RECOVERY_SHORT_TIMELINE_SPAN_SECONDS = 60.0
RECOVERY_OBSERVED_PAUSE_SECONDS = 5.0
INITIAL_SHORT_CLOCK_SECONDS = 5 * 60


class PeriodTracker:
    """Period state; update() is retained for callers tracking trusted clocks."""

    def __init__(self, start_period=1):
        self.current_period = start_period
        self.last_stable_game_clock = None
        self.RESET_THRESHOLD = 200.0
        self.END_OF_PERIOD_WINDOW = 300.0

    def update(self, game_clock_seconds):
        if game_clock_seconds is None:
            return self.current_period
        if self.last_stable_game_clock is not None:
            delta = game_clock_seconds - self.last_stable_game_clock
            if delta > self.RESET_THRESHOLD and self.last_stable_game_clock < self.END_OF_PERIOD_WINDOW:
                self.current_period += 1
        self.last_stable_game_clock = game_clock_seconds
        return self.current_period


class ClockCleaner:
    """Streaming cleaner with delayed confirmation and observed-point backfill.

    Starts, resets (including near 20:00), and clock corrections over two seconds
    need sustained evidence. Ordinary plausible countdowns remain immediate.
    restrict_first_timestamp is a legacy parameter name: True now confirms a
    start at any clock value. A short initial countdown also has to stop and
    resume, since pregame timers can run at the same speed as the game clock.
    False is an explicit trusted partial-capture seed. start_period supplies
    initial identity; no period number is inferred from video position.
    """

    def __init__(self, restrict_first_timestamp=True, start_period=1):
        self.period_tracker = PeriodTracker(start_period=start_period)
        self.restrict_first_timestamp = restrict_first_timestamp
        self.last_valid_game_clock = None
        self.last_valid_video_time = None
        self.last_video_time = None
        self._pending_period_readings = []
        self._pending_target = None

    def process(self, video_time, game_clock_seconds):
        """Return valid, game_clock_seconds, period, status, reason, and backfill.

        recovered_readings contains earlier (video_time, clock) pairs confirmed
        in this result's period. Persist them with the current reading. Pending
        candidates never mutate accepted state. None calls do not contribute
        evidence, so offline raw replay and live missing-frame calls agree.
        """
        period = self.period_tracker.current_period
        result = dict(valid=False, game_clock_seconds=None, period=period,
                      status='REJECTED', reason='Awaiting sustained clock evidence')
        if not math.isfinite(video_time) or video_time < 0:
            result['reason'] = 'Invalid video timestamp'
            return result
        if game_clock_seconds is None:
            result.update(status='NO_DATA', reason=None,
                          game_clock_seconds=self.last_valid_game_clock)
            return result
        clock = game_clock_seconds
        if not math.isfinite(clock) or not 0 <= clock <= MAX_ABSOLUTE_CLOCK_SECONDS:
            result['reason'] = 'Game clock outside plausible absolute range'
            return result
        # Duplicate detections cannot count as independent confirmation samples.
        if self.last_video_time is not None and video_time <= self.last_video_time:
            result['reason'] = 'Duplicate or out-of-order timestamp'
            return result
        self.last_video_time = video_time
        last = self.last_valid_game_clock
        elapsed = video_time - self.last_valid_video_time if last is not None else 0

        initial = last is None and self.restrict_first_timestamp
        regulation_reset = (
            last is not None and last < self.period_tracker.END_OF_PERIOD_WINDOW
            and clock - last > self.period_tracker.RESET_THRESHOLD
            and (period < 3 or clock >= 1150)  # Also preserve 20-minute playoff OT.
        )
        overtime_reset = (last is not None and period == 3 and last < 180
                          and 240 <= clock <= 300
                          and clock - last > self.period_tracker.RESET_THRESHOLD)
        if (not overtime_reset and period == 3 and clock < 240
                and self._pending_target == period + 1 and self._pending_period_readings):
            # A late first read or sparse OCR can take the countdown below the
            # start band before it has collected enough evidence to confirm OT.
            previous_time, previous_clock = self._pending_period_readings[-1]
            first_time, first_clock = self._pending_period_readings[0]
            gap = video_time - previous_time
            span = video_time - first_time
            overtime_reset = (
                first_clock <= 300 and 0 < gap <= RECOVERY_MAX_PREFIX_GAP_SECONDS
                and span <= RECOVERY_MAX_SPAN_SECONDS
                and len(self._pending_period_readings) < RECOVERY_MAX_READINGS
                and -1 <= previous_clock - clock <= gap + 2
                and -1 <= first_clock - clock <= span + 2
            )
        next_period = regulation_reset or overtime_reset
        correction = last is not None and 2 < clock - last <= 120 and not next_period
        recovered = []
        if initial or next_period or correction:
            target = period + 1 if next_period else period
            enough_break = (
                not next_period or overtime_reset
                or elapsed >= last + RECOVERY_MIN_BREAK_SECONDS + 1200 - clock
            )
            confirmed = self._observe_candidate(video_time, clock, target, enough_break, initial=initial)
            if not confirmed:
                return result
            recovered = confirmed[:-1]
            period = target
        else:
            plausible, reason = self._is_plausible_game_clock(clock, last, elapsed)
            if not plausible:
                result['reason'] = reason
                return result
            self._pending_period_readings.clear()

        # Assign only the explicitly confirmed target: a mid-period correction
        # must not accidentally trigger PeriodTracker.update()'s reset heuristic.
        self.last_valid_video_time = video_time
        self.last_valid_game_clock = clock
        self.period_tracker.current_period = period
        self.period_tracker.last_stable_game_clock = clock
        result.update(valid=True, game_clock_seconds=clock, period=period,
                      status='ACCEPTED', reason=None, recovered_readings=recovered)
        return result

    def confirm_sudden_death(self, feed, game_id):
        """Recover a short P4 countdown corroborated by the final NHL goal."""
        pending = self._pending_period_readings
        if (self.period_tracker.current_period != 3 or self._pending_target != 4
                or len(pending) < 4
                or self.last_valid_game_clock is None
                or self.last_valid_game_clock >= 180
                or pending[0][0] - self.last_valid_video_time < 30 + self.last_valid_game_clock
                or pending[0][1] - pending[-1][1] < 3):
            return []
        if (str(feed.get("id")) != str(game_id) or feed.get("gameType") == 3
                or feed.get("gameState") not in ("FINAL", "OFF")):
            return []
        for play in reversed(feed.get("plays") or []):
            period = play.get("periodDescriptor") or {}
            if period.get("number") != 4 or play.get("typeDescKey") != "goal":
                continue
            try:
                goal_clock = clock_str_to_seconds(play.get("timeRemaining"))
            except ValueError:
                return []
            if abs(pending[-1][1] - goal_clock) <= 1.5:
                recovered = list(pending)
                pending.clear()
                return recovered
            return []
        return []

    def _observe_candidate(self, video_time, clock, target, enough_break, *, initial):
        pending = self._pending_period_readings
        if self._pending_target != target:
            pending.clear()
        self._pending_target = target
        if pending:
            gap = video_time - pending[-1][0]
            drop = pending[-1][1] - clock
            span = video_time - pending[0][0]
            total_drop = pending[0][1] - clock
            if not (
                0 < gap <= RECOVERY_MAX_PREFIX_GAP_SECONDS
                and span <= RECOVERY_MAX_SPAN_SECONDS
                and len(pending) < RECOVERY_MAX_READINGS
                and -1 <= drop <= gap + 2
                and -1 <= total_drop <= span + 2
            ):
                pending.clear()
        pending.append((video_time, clock))

        # Sparse points can be backfilled once a recent, dense countdown proves
        # continuity. A collection of isolated hits cannot confirm by itself.
        dense_start = len(pending) - 1
        while dense_start > 0:
            if pending[dense_start][0] - pending[dense_start - 1][0] > RECOVERY_MAX_SAMPLE_GAP_SECONDS:
                break
            dense_start -= 1
        dense_span = video_time - pending[dense_start][0]
        countdown = pending[0][1] - clock
        if (len(pending) - dense_start < RECOVERY_MIN_READINGS
                or dense_span < RECOVERY_MIN_SPAN_SECONDS
                or countdown < RECOVERY_MIN_COUNTDOWN_SECONDS):
            return []

        if (initial and pending[0][1] <= INITIAL_SHORT_CLOCK_SECONDS
                and not self._has_resumed_short_clock(pending, clock)):
            return []

        # Missing video may remove the intermission entirely. In that case a
        # running studio timer is insufficient: require locally observed pauses.
        # Long gaps without detections are NOT evidence that the clock stopped.
        if not enough_break:
            pause = sum(
                b[0] - a[0] for a, b in zip(pending, pending[1:])
                if b[0] - a[0] <= 5 and abs(a[1] - b[1]) <= 0.25
            )
            if (video_time - pending[0][0] < RECOVERY_SHORT_TIMELINE_SPAN_SECONDS
                    or pause < RECOVERY_OBSERVED_PAUSE_SECONDS):
                return []
        confirmed = list(pending)
        pending.clear()
        return confirmed

    @staticmethod
    def _has_resumed_short_clock(readings, current_clock):
        # A countdown that freezes at zero is still a timer. Require a single
        # observed pause followed by renewed countdown. Brief duplicate reads
        # scattered across a running clock do not add up to a stoppage.
        pause_time, pause_clock = readings[0]
        for (previous_time, _), (timestamp, clock) in zip(readings, readings[1:]):
            if timestamp - previous_time > 5 or abs(clock - pause_clock) > 0.25:
                pause_time, pause_clock = timestamp, clock
            if timestamp - pause_time >= RECOVERY_OBSERVED_PAUSE_SECONDS and pause_clock - current_clock >= 3:
                return True
        return False

    def _is_plausible_game_clock(self, new_clock, last_clock, elapsed_video_time):
        """Immediate continuation rules; starts and jumps are handled above."""
        if last_clock is None:
            return True, None  # Explicit unrestricted seed.
        if last_clock < 180:
            continuation = new_clock < 240
            regulation = 1140 <= new_clock <= 1200
            overtime = self.period_tracker.current_period >= 3 and 240 <= new_clock <= 300
            if not (continuation or regulation or overtime):
                return False, 'Intermission guard: clock is not a continuation'

        delta = last_clock - new_clock
        max_drop = 2.0 + 2.0 * elapsed_video_time
        if 0 <= delta <= max_drop:
            return True, None
        if -2 <= delta < 0:
            return True, None
        if delta > max_drop:
            return False, (f'Delta too large: clock dropped {delta:.1f}s '
                           f'(max {max_drop:.1f}s for {elapsed_video_time:.1f}s elapsed)')
        return False, 'Clock increase is not a supported reset or correction'
