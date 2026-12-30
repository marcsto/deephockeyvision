# The two game-clock helpers the clock database uses
# (clock_str_to_seconds, time_in_sec_from_start).
# The recorder imports this module during games.


def clock_str_to_seconds(clock_str):
    """
    Converts a clock string in the format "MM:SS" to total seconds.
    
    :param clock_str: Clock string in "MM:SS" format.
    :return: Total seconds as an integer.
    """
    if not clock_str or len(clock_str) != 5 or clock_str[2] != ':':
        raise ValueError("Invalid clock string format. Expected 'MM:SS'.")
    
    minutes, seconds = map(int, clock_str.split(':'))
    return minutes * 60 + seconds


def time_in_sec_from_start(period, time_remaining, game_id=None):
    """
    Converts period and seconds remaining into total seconds from the start of the game.
    
    :param period: The current period (1-indexed).
    :param time_remaining: Either an int representing seconds remaining in the current period, or a string in the format "MM:SS'.
    :param game_id: Optional game ID to determine if it's a playoff game (20 min OT) vs regular season (5 min OT).
    :return: Total seconds from the start of the game.
    """
    if isinstance(time_remaining, str):
        seconds_remaining = clock_str_to_seconds(time_remaining)
    elif isinstance(time_remaining, int):
        seconds_remaining = time_remaining
    else:
        raise ValueError("time_remaining must be either an int or a string in 'MM:SS' format.")    

    # Determine Period 4 (OT) length
    # Regular Season: 5 mins (300s)
    # Playoffs (03): 20 mins (1200s)
    ot_length = 300
    if game_id:
        g_str = str(game_id)
        if len(g_str) >= 6 and g_str[4:6] == '03':
            ot_length = 1200

    if period <= 3:
        return (period - 1) * 1200 + (1200 - seconds_remaining)
    elif period == 4:
        return 3600 + (ot_length - seconds_remaining)
    else:
        # Period 5+ (Shootout or Multi-OT)
        # If playoffs, P5 is just another 20 min OT (Period 5).
        # If regular, P5 is Shootout.
        if ot_length == 1200:
            # Playoffs: All OTs are 20 mins
            # P4 starts at 3600. P5 starts at 3600 + 1200 = 4800.
            return 3600 + (period - 4) * 1200 + (1200 - seconds_remaining)
        else:
            # Regular Season: P5 is Shootout (no real time, but let's append it)
            return 3600 + ot_length + (300 - seconds_remaining)
