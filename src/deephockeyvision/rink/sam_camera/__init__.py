"""Differentiable SAM-feature camera location + PTZ solver.

Fits a metric broadcast-camera pose (shared mount position + per-frame pan/tilt/
roll/zoom) to the cleaned rink-feature masks from
``deephockeyvision.rink.sam_feature_filter`` by minimizing a robust chamfer distance
between projected analytical rink primitives and the SAM evidence. No rink
keypoint network is involved; the goal is high-quality camera ground truth from
trusted frames.

The pieces:
  * ``camera_model`` -- differentiable pinhole projection (PyTorch), reproducing
    ``rink.projection.look_at_homography`` plus an explicit roll DOF.
  * ``rink_primitives`` -- world-space sample points for the focus features
    (vertical far-board kickplate, blue lines, center red line, faceoff dots,
    ice edge).
  * ``objective`` -- per-feature distance fields + occlusion-aware robust chamfer.
  * ``solver`` -- coarse-to-fine optimizer; shared-center bundle over trusted
    frames with per-frame PTZ.
  * ``dataset`` -- load filtered SAM frames (feature masks + occluders + prior).
  * ``evaluate`` -- held-out reprojection error vs the manual keypoint corpus.
"""

from __future__ import annotations
