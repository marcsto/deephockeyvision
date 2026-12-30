"""Trajectory smoothing over the production player-XY output.

Post-processes ``rink.batch_process`` per-clip JSON: smooths the solved camera
trajectory (the common-mode noise on every player), re-projects the stored
detection footpoints, then tracks and smooths players in rink coordinates.
Geometry-only — no video decode, no re-solving.
"""
