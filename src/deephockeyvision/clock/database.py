# The clock_sync table in game_data.db.
# The recorder imports this module for live clock reading during games,
# so a change here reaches live recordings.
import sqlite3
from datetime import datetime, timezone

from deephockeyvision.clock.game_time import time_in_sec_from_start


MAX_SHORT_FILL_SECONDS = 30
MAX_EXACT_COUNTDOWN_FILL_SECONDS = 90
EXACT_COUNTDOWN_TOLERANCE_SECONDS = 2


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def drop_table_if_exists(conn, cursor):
    cursor.execute("DROP TABLE IF EXISTS clock_sync")
    conn.commit()

def create_clock_sync_table(conn, cursor):
    """
    Creates the clock_sync table in the SQLite database.
    """

    # Drop the table if it exists (for testing purposes)
    #cursor.execute("DROP TABLE IF EXISTS clock_sync")

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS clock_sync (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        videoTimestamp INTEGER NOT NULL,
        period INTEGER NOT NULL,
        secondsFromStart INTEGER NOT NULL,
        UNIQUE(videoTimestamp, secondsFromStart)
    )
    ''')
    conn.commit()


def create_pbp_clock_observations_table(conn, cursor):
    """
    Creates the pbp_clock_observations table in the SQLite database.
    """
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS pbp_clock_observations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        utcTimestamp TEXT NOT NULL,
        period INTEGER,
        periodType TEXT,
        timeRemaining TEXT,
        secondsRemaining INTEGER,
        secondsFromStart INTEGER,
        running INTEGER NOT NULL,
        inIntermission INTEGER NOT NULL,
        gameState TEXT,
        playCount INTEGER,
        lastEventId INTEGER,
        lastEventSecondsFromStart INTEGER
    )
    ''')
    cursor.execute('''
    CREATE INDEX IF NOT EXISTS idx_pbp_clock_observations_utc
    ON pbp_clock_observations (utcTimestamp)
    ''')
    cursor.execute('''
    CREATE INDEX IF NOT EXISTS idx_pbp_clock_observations_game_sec
    ON pbp_clock_observations (secondsFromStart)
    ''')
    conn.commit()


def create_video_time_anchors_table(conn, cursor):
    """
    Creates the video_time_anchors table in the SQLite database.
    """
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS video_time_anchors (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        utcTimestamp TEXT NOT NULL,
        videoTimestamp REAL NOT NULL,
        anchorType TEXT NOT NULL,
        source TEXT,
        details TEXT,
        UNIQUE(utcTimestamp, videoTimestamp, anchorType)
    )
    ''')
    cursor.execute('''
    CREATE INDEX IF NOT EXISTS idx_video_time_anchors_utc
    ON video_time_anchors (utcTimestamp)
    ''')
    conn.commit()


def _safe_seconds_from_start(period, time_remaining, game_id=None):
    if period is None or time_remaining is None:
        return None

    try:
        period = int(period)
        if period < 1:
            return None
        if isinstance(time_remaining, float):
            time_remaining = int(time_remaining)
        return time_in_sec_from_start(period, time_remaining, game_id)
    except (TypeError, ValueError):
        return None


def log_pbp_clock_observation(conn, json_data, game_id=None, utc_timestamp=None):
    if utc_timestamp is None:
        utc_timestamp = utc_now_iso()

    period_descriptor = json_data.get("periodDescriptor") or {}
    clock = json_data.get("clock") or {}
    plays = json_data.get("plays") or []

    period = period_descriptor.get("number")
    period_type = period_descriptor.get("periodType")
    time_remaining = clock.get("timeRemaining")
    seconds_remaining = clock.get("secondsRemaining")
    seconds_from_start = _safe_seconds_from_start(period, seconds_remaining, game_id)

    play_count = len(plays) if isinstance(plays, list) else None
    last_event_id = None
    last_event_seconds_from_start = None

    if isinstance(plays, list) and plays:
        last_play = plays[-1]
        last_event_id = last_play.get("eventId")
        last_play_period = last_play.get("periodDescriptor", {}).get("number")
        last_play_time_remaining = last_play.get("timeRemaining")
        last_event_seconds_from_start = _safe_seconds_from_start(
            last_play_period,
            last_play_time_remaining,
            game_id,
        )

    conn.execute("""
        INSERT INTO pbp_clock_observations (
            utcTimestamp,
            period,
            periodType,
            timeRemaining,
            secondsRemaining,
            secondsFromStart,
            running,
            inIntermission,
            gameState,
            playCount,
            lastEventId,
            lastEventSecondsFromStart
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        utc_timestamp,
        period,
        period_type,
        time_remaining,
        seconds_remaining,
        seconds_from_start,
        int(bool(clock.get("running"))),
        int(bool(clock.get("inIntermission"))),
        json_data.get("gameState"),
        play_count,
        last_event_id,
        last_event_seconds_from_start,
    ))
    conn.commit()


def log_video_time_anchor(conn, video_ts, utc_timestamp=None, anchor_type="manual", source=None, details=None):
    if utc_timestamp is None:
        utc_timestamp = utc_now_iso()

    conn.execute("""
        INSERT OR IGNORE INTO video_time_anchors (
            utcTimestamp,
            videoTimestamp,
            anchorType,
            source,
            details
        )
        VALUES (?, ?, ?, ?, ?)
    """, (utc_timestamp, video_ts, anchor_type, source, details))
    conn.commit()


def log_clock_point(conn, video_ts, period, time_remaining, game_id=None):
    secondsFromStart = time_in_sec_from_start(period, int(time_remaining), game_id)
    conn.execute("""
        INSERT OR IGNORE INTO clock_sync (videoTimestamp, period, secondsFromStart)
        VALUES (?, ?, ?)
    """, (video_ts, period, secondsFromStart))
    # No commit() needed if using context manager in modern python sqlite3, 
    # but explicit commit is safer for loops:
    conn.commit()


def fill_missing_timestamps(conn):
    print("Post-processing: Filling missing timestamps...")
    cursor = conn.cursor()
    cursor.execute("SELECT videoTimestamp, period, secondsFromStart FROM clock_sync ORDER BY videoTimestamp ASC")
    rows = cursor.fetchall()
    
    new_entries = []
    
    for i in range(1, len(rows)):
        prev_ts, prev_period, prev_game_sec = rows[i-1]
        curr_ts, curr_period, curr_game_sec = rows[i]
        
        # Only fill if same period
        if prev_period != curr_period:
            continue
            
        game_sec_diff = curr_game_sec - prev_game_sec
        video_ts_diff = curr_ts - prev_ts
        countdown_slack = video_ts_diff - game_sec_diff

        is_short_gap = game_sec_diff < MAX_SHORT_FILL_SECONDS
        is_exact_countdown_gap = (
            game_sec_diff <= MAX_EXACT_COUNTDOWN_FILL_SECONDS
            and abs(countdown_slack) <= EXACT_COUNTDOWN_TOLERANCE_SECONDS
        )
        
        # Always backfill short intra-period gaps.
        # For longer gaps, only interpolate when the video and game clock deltas
        # closely match a continuous countdown. This avoids guessing through long
        # stoppages, replays, or commercials while still recovering missed OCR
        # streaks from live play.
        if 1 < game_sec_diff and (is_short_gap or is_exact_countdown_gap):
            # Work backwards from current
            for offset in range(1, game_sec_diff):
                fill_game_sec = curr_game_sec - offset
                fill_video_ts = curr_ts - offset
                
                # Safety check: don't go before previous video timestamp
                if fill_video_ts <= prev_ts:
                    break
                    
                new_entries.append((fill_video_ts, curr_period, fill_game_sec))
    
    if new_entries:
        print(f"Adding {len(new_entries)} interpolated timestamps...")
        cursor.executemany("INSERT OR IGNORE INTO clock_sync (videoTimestamp, period, secondsFromStart) VALUES (?, ?, ?)", new_entries)
        conn.commit()
    else:
        print("No missing timestamps found to fill.")


def get_latest_video_timestamp(conn):
    cursor = conn.cursor()
    # Check if table exists first
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='clock_sync'")
    if not cursor.fetchone():
        return None
        
    cursor.execute("SELECT MAX(videoTimestamp) FROM clock_sync")
    result = cursor.fetchone()
    return result[0] if result else None
