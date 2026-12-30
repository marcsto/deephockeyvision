"""Same-frame detection de-duplication (Stage B, step 1).

YOLO (and the identity pipeline's box merging) sometimes reports one player
twice in a frame — a body box and a body-plus-stick box, or an NMS miss. The
duplicate is near-identical in image space, so it survives as a second
detection, spawns a rival track, and downstream mutual exclusion strands one
of the two. This collapses those pairs before tracking.

The signature of a duplicate is high image-IoU (two boxes of *one* player),
optionally corroborated by a tiny rink-space separation. Two real players
battling for the puck produce *adjacent* boxes (moderate IoU) that are ~a body
width apart on the ice — the rink-distance corroboration keeps them separate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DedupConfig:
    iou_merge: float = 0.55  # image-IoU above this alone marks a duplicate
    iou_corroborate: float = 0.30  # this IoU *and* a small rink gap also marks one
    rink_gap_in: float = 20.0  # duplicates land within ~a body width on the ice
    # De-merge sibling points from DIFFERENT boxes (the
    # 3-points-for-2-players case): the merged box outputs {p1, p2} while the
    # overlapping neighbour box also covers p2 — collapse near-coincident
    # POINTS regardless of box IoU. Tighter than rink_gap_in: two real
    # battling players stand >= ~20 in apart.
    point_gap_in: float = 12.0
    # NMS-free YOLO can emit a shrinking torso/leg fragment beside a fuller
    # box for the same player.  Those pairs may have low ordinary IoU even
    # though the smaller box substantially overlaps the larger one and both
    # learned footpoints land on the same skates.  Keep this rule deliberately
    # narrower than the general rink-gap corroboration: real players in a
    # scrum can be close, but they should not also look like a nested
    # partial/full pair with coincident model points.
    # Val40 sweep (2026-07-16): 1.5x merged genuine contact pairs; >=2.5x
    # retained the Guhle 115-117 fragments and every reference-visible candidate
    # was two boxes for the same player (31/31, zero real-player collapses).
    partial_area_ratio: float = 2.5
    partial_small_covered: float = 0.50
    partial_fallback_covered: float = 0.90
    partial_rink_gap_in: float = 20.0
    partial_model_gap_px: float = 10.0
    partial_bottom_gap_frac: float = 0.10


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-9)


def _intersection_area(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))


def _team_conflict(a: dict, b: dict) -> bool:
    ta, tb = a.get("team"), b.get("team")
    if ta in (None, "unknown") or tb in (None, "unknown") or ta == tb:
        return False
    # This guard controls which member SURVIVES a group the historical dedup
    # may already collapse.  Even a low-confidence home/away/ref disagreement
    # means completeness is not reliable enough to overrule detector score.
    return True


def _partial_parent(child: dict, parent: dict, cfg: DedupConfig) -> bool:
    """Whether ``child`` is a partial-player box duplicated by ``parent``.

    The relation is directional so the collapse can retain the complete box
    even when the detector assigns the partial crop slightly higher confidence.
    """
    if child.get("demerge_group") is not None or parent.get("demerge_group") is not None:
        return False
    if _team_conflict(child, parent):
        return False
    cb, pb = child["bbox"], parent["bbox"]
    ca = max(0.0, (cb[2] - cb[0]) * (cb[3] - cb[1]))
    pa = max(0.0, (pb[2] - pb[0]) * (pb[3] - pb[1]))
    if ca <= 0.0 or pa < cfg.partial_area_ratio * ca:
        return False
    # This rule exists to correct a specific score-order failure: the fragment
    # would win because YOLO scored it above the full box.  If the full box is
    # already higher-confidence, historical dedup/association needs no
    # completeness override.  The guard removed the sole genuine two-player
    # collapse in the frozen 181-clip audit while retaining Guhle f115-116.
    if float(child.get("conf") or 0.0) <= float(parent.get("conf") or 0.0):
        return False
    covered = _intersection_area(cb, pb) / ca
    if covered < cfg.partial_small_covered:
        return False
    height = max(cb[3] - cb[1], pb[3] - pb[1], 1.0)
    if abs(cb[3] - pb[3]) > max(4.0, cfg.partial_bottom_gap_frac * height):
        return False
    if child.get("x_in") is None or parent.get("x_in") is None:
        return False
    rink_gap = float(np.hypot(child["x_in"] - parent["x_in"], child["y_in"] - parent["y_in"]))
    if rink_gap > cfg.partial_rink_gap_in:
        return False
    model_fields = ("u_model", "v_model")
    if all(d.get(k) is not None for d in (child, parent) for k in model_fields):
        model_gap = float(
            np.hypot(child["u_model"] - parent["u_model"], child["v_model"] - parent["v_model"])
        )
        return model_gap <= cfg.partial_model_gap_px
    # Payloads without learned model points get only the conservative, nearly
    # contained form of the rule.
    return covered >= cfg.partial_fallback_covered


def _is_duplicate(a: dict, b: dict, cfg: DedupConfig) -> bool:
    ga, gb = a.get("demerge_group"), b.get("demerge_group")
    if ga is not None and ga == gb:
        # siblings from ONE de-merged box are intentionally distinct players
        # sharing a bbox (image IoU 1.0) — never duplicates of each other
        return False
    if _partial_parent(a, b, cfg) or _partial_parent(b, a, cfg):
        return True
    iou = _iou(a["bbox"], b["bbox"])
    if iou >= cfg.iou_merge:
        return True
    gap = None
    if a.get("x_in") is not None and b.get("x_in") is not None:
        gap = float(np.hypot(a["x_in"] - b["x_in"], a["y_in"] - b["y_in"]))
    if iou >= cfg.iou_corroborate and gap is not None and gap <= cfg.rink_gap_in:
        return True
    # cross-box point coincidence (a de-merged sibling vs the neighbour box
    # that also sees that player): only when at least one side is a sibling —
    # plain boxes keep the historical IoU-gated behaviour
    return (ga is not None or gb is not None) and gap is not None and gap <= cfg.point_gap_in


def _score(det: dict) -> float:
    conf = det.get("conf")
    base = float(conf) if conf is not None else 0.0
    # a dedicated single box beats a de-merged sibling at the same spot; among
    # siblings, higher presence wins
    if det.get("demerge_group") is not None:
        return base - 0.5 + 0.1 * float(det.get("demerge_presence") or 0.0)
    return base


def dedup_frame(detections: list[dict], config: DedupConfig | None = None) -> list[dict]:
    """Collapse duplicate boxes in one frame; keep the highest-confidence member.

    Union-find over the duplicate relation so a chain (A~B, B~C) collapses to
    one detection. The survivor carries ``dup_count`` (how many boxes merged
    into it, ``1`` = no merge) for downstream diagnostics; input dicts are not
    mutated.
    """
    cfg = config or DedupConfig()
    n = len(detections)
    if n <= 1:
        return [dict(d, dup_count=1) for d in detections]

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if find(i) != find(j) and _is_duplicate(detections[i], detections[j], cfg):
                parent[find(i)] = find(j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    out: list[dict] = []
    for members in groups.values():
        # A partial crop can have marginally higher detector confidence than
        # the full-player box (the Guhle 114-117 failure).  Once the pair has
        # passed the guarded partial/full test, remove partial children from
        # survivor consideration and use the historical score among the
        # remaining complete boxes.
        partial_children = {
            i
            for i in members
            if any(i != j and _partial_parent(detections[i], detections[j], cfg) for j in members)
        }
        complete = [i for i in members if i not in partial_children] or members
        best = max(complete, key=lambda i: _score(detections[i]))
        out.append(dict(detections[best], dup_count=len(members)))
    return out
