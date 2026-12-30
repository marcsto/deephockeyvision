"""Higher-level hockey metrics computed from vision-derived rink data.

This package consumes the outputs of the vision pipeline (camera solves,
tracks, normalized reference data) and turns them into game-level
analytics. The first metric is zone time (``zone_time``): how much of the
running clock each team spends in the offensive / neutral / defensive zone,
using the solved broadcast-camera aim point as a proxy for where play is.

Modules:

* ``zones`` - rink-zone geometry plus the per-period defending-side model
  (period end switches, playoff and regular-season overtime, shootout
  exclusion).
* ``zone_time`` - the zone-time metric: per-sample series, binned timeline,
  and full-game aggregates for a processed game directory.
* ``zone_time_report`` - self-contained HTML report (timeline + aggregates).
* ``camera_zone_validation`` - measures how well the camera aim point
  approximates the puck's zone, using goal clips with reference puck positions.
"""
