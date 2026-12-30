"""The identity assignment engine (P4): tracklets -> players, from video evidence only.

Given per-tracklet evidence (crop-net posteriors + embedding), the game
roster, the shift chart, and the clip's game clock, assign each tracklet a
dressed player or ``unknown`` under the hard constraint that two temporally
overlapping tracklets never share a player. Disjoint tracklets may (track
fragments of one player).

Cost of (tracklet, candidate) = weighted sum of
  - number:      -log P(candidate.sweater | crops)
  - team:        -log P(candidate.side | crops)
  - position:    goalie vs skater from the position head
  - availability: shift-chart distance at the tracklet's game time (soft; the
    optional hard exclusion applies only far from the shift boundaries)
plus an optional second pass where confidently-identified tracklets deposit
embeddings into a per-game gallery and remaining tracklets earn a similarity
discount toward gallery players ("good frames help other parts of the game").

Solver: greedy best-margin seeding + ICM sweeps (each tracklet re-picks its
best candidate given the others fixed). Clip-scale instances (~10^2 tracklets
x ~40 candidates) sit far below where an ILP would earn its complexity.

``unknown`` absorbs crowd/refs/weak evidence at a fixed cost; per-tracklet
posteriors (softmax over candidate costs) expose calibrated confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from deephockeyvision.identity.clock import GameClock
from deephockeyvision.identity.evidence import TrackletEvidence
from deephockeyvision.identity.game_roster import GamePlayer, GameRoster
from deephockeyvision.identity.shift_charts import (
    STRICT_OUTSIDE_SEC,
    ShiftChart,
    strict_shift_exclusion_enabled,
)

TEAM_SIDE_INDEX = {"home": 0, "away": 1}


@dataclass
class AssignConfig:
    w_number: float = 1.0
    w_team: float = 0.7
    w_position: float = 0.3
    w_availability: float = 4.0  # cost at fully-unavailable (>= cap seconds outside shift)
    availability_cap_sec: float = 30.0
    # Sits between "everything flat" (~5.10: number 4.61 + team 0.49) which
    # must fall to unknown, and "team known, number unread" (~4.68) which
    # should still be assigned so shift-chart elimination can work.
    unknown_cost: float = 5.0
    icm_passes: int = 3
    use_gallery: bool = True
    w_gallery: float = 0.8
    gallery_margin: float = 1.5  # pass-1 margin required to deposit an exemplar
    posterior_temperature: float = 1.0
    availability_samples: int = 5
    # Availability exclusion (default OFF):
    # with a valid clock + shift chart, a candidate who is at least
    # ``availability_hard_min_outside_sec`` outside every one of his shifts at
    # EVERY sampled instant of the span is excluded outright (cost inf) —
    # confident number misreads must not be able to outbid the soft
    # availability cost and name someone on the bench. Missing chart rows
    # alone are insufficient evidence. The threshold stays well above shift-
    # boundary timing slop and below availability_cap_sec.
    availability_hard_exclude: bool = field(default_factory=strict_shift_exclusion_enabled)
    availability_hard_min_outside_sec: float = STRICT_OUTSIDE_SEC
    # Players the crop net does not know under tonight's number.
    # The number head recognises players rather than reading digits, so for a
    # player it never trained on, or trained on under another number, the
    # probability of his roster number is not evidence. With
    # ``novel_players`` on and a ``trained_numbers`` map supplied to ``solve``:
    #   * his number cost is capped at ``novel_number_cost`` (so team, position,
    #     shift chart and elimination decide, instead of a confident misread);
    #   * a number he DID wear in training counts as a read of him ("alias"),
    #     unless a dressed teammate wears that number tonight.
    # Alone (2026-11-15) this was NOT adopted: a capped candidate also absorbed
    # known players' weak reads. PRODUCTION since 2026-11-17 together with the
    # digit reader below: the reader decides the
    # capped players. Needs the checkpoint's player_numbers map; without it
    # there are no novel players and this is a no-op.
    novel_players: bool = True
    novel_number_cost: float = 3.0
    novel_alias: bool = True
    # Digit reader (PRODUCTION since 2026-11-17, number_reader_v2 since 2026-12-09): evidence.reader_logp, a posterior over the number from
    # a reader trained to read digits (not recognise players) and to abstain. reader_cost(n) = -log P(n) -
    # log 99: 0 when it read nothing, negative when it read n, positive when it read something else.
    # "novel": players the crop net does not know under tonight's number get their cap moved to
    #          novel_number_cost + reader_cost (needs novel_players + trained_numbers).
    # "all":   additionally every candidate's cost gets w_reader * reader_cost (a read can veto a misrecognition).
    # Inert when evidence.reader_logp is None (no reader attached); "off" is the rollback.
    reader_mode: str = "all"
    w_reader: float = 1.0
    reader_cost_clip: float = 6.0
    reader_veto_clip: float = 2.0   # "all": most a read of ANOTHER number can add to a player the crop net knows


@dataclass
class TrackletAssignment:
    tracklet_id: int
    player_id: int | None
    sweater: int | None = None
    team_side: str | None = None
    confidence: float = 0.0  # posterior mass of the chosen candidate
    margin: float = 0.0  # runner-up cost - chosen cost
    cost: float = 0.0
    source: str = "assign"  # assign | unknown


@dataclass
class _Problem:
    evidences: list[TrackletEvidence]
    spans: list[tuple[float, float]]  # video-time span per tracklet
    overlaps: list[set[int]]  # indices of overlapping tracklets
    candidates: list[GamePlayer]
    cost: np.ndarray  # (n_tracklets, n_candidates + 1), last col = unknown
    posteriors: np.ndarray = field(default=None)  # type: ignore[assignment]


def availability_penalty(
    player: GamePlayer,
    span: tuple[float, float],
    clock: GameClock | None,
    shifts: ShiftChart | None,
    cfg: AssignConfig,
) -> float:
    """0 while the player is on the ice through the span, ramping to 1 outside."""
    if clock is None or shifts is None or not clock.valid:
        return 0.0
    times = np.linspace(span[0], span[1], cfg.availability_samples)
    outside = []
    for t in times:
        elapsed = clock.elapsed_at(float(t))
        if elapsed is None:
            return 0.0
        outside.append(
            min(shifts.seconds_outside_shift(player.player_id, clock.period, elapsed), cfg.availability_cap_sec)
        )
    return float(np.mean(outside)) / cfg.availability_cap_sec


def availability_min_outside(
    player: GamePlayer,
    span: tuple[float, float],
    clock: GameClock | None,
    shifts: ShiftChart | None,
    cfg: AssignConfig,
) -> float | None:
    """Smallest seconds-outside-shift over the sampled span (None = no basis).

    inf means the player has no shifts at all (scratch / missing rows)."""
    if clock is None or shifts is None or not clock.valid:
        return None
    times = np.linspace(span[0], span[1], cfg.availability_samples)
    worst_case_min = float("inf")
    for t in times:
        elapsed = clock.elapsed_at(float(t))
        if elapsed is None:
            return None
        worst_case_min = min(
            worst_case_min, shifts.seconds_outside_shift(player.player_id, clock.period, elapsed)
        )
    return worst_case_min


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def compute_exclusions(
    tracklet_boxes: dict[int, dict[int, tuple]],
    *,
    same_player_iou: float = 0.45,
    tiny_overlap_frames: int = 6,  # ~0.2 s at the 30 fps processing rate
    tiny_overlap_iou: float = 0.05,
) -> dict[int, set[int]]:
    """Mutual-exclusion pairs: temporally overlapping AND spatially distinct.

    A duplicate pair of tracklets on one player (e.g. a body box and a
    body+stick box splitting a trajectory) co-exists briefly with nearly
    identical boxes; treating them as rivals hands the true identity to one
    and forces the other into a wrong low-confidence claim. If the mean IoU
    over shared frames is high they are the same person — NOT exclusive.

    **Tiny overlaps** (<= a few frames) with any box contact are handoffs of
    one player between a dying and a rising tracklet (net-post box splits,
    occlusion re-emergence) — also NOT exclusive. Two truly distinct players
    co-visible that briefly have near-zero IoU and stay rivals.
    """
    ids = list(tracklet_boxes)
    exclusions: dict[int, set[int]] = {tid: set() for tid in ids}
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            shared = tracklet_boxes[a].keys() & tracklet_boxes[b].keys()
            if not shared:
                continue  # temporally disjoint -> may share a player (fragments)
            mean_iou = float(np.mean([_iou(tracklet_boxes[a][f], tracklet_boxes[b][f]) for f in shared]))
            if mean_iou >= same_player_iou:
                continue  # spatial duplicates of one player
            if len(shared) <= tiny_overlap_frames and mean_iou >= tiny_overlap_iou:
                continue  # boundary handoff of one player
            exclusions[a].add(b)
            exclusions[b].add(a)
    return exclusions


def relax_exclusions_by_evidence(
    exclusions: dict[int, set[int]],
    evidences: list[TrackletEvidence],
    *,
    min_number_conf: float = 0.5,
) -> dict[int, set[int]]:
    """Drop rival edges between tracklets whose evidence AGREES on identity.

    Sweater numbers are unique within a team, so two temporally-overlapping
    tracklets both confidently reading the same number on the same side are
    two views of ONE player (a duplicate-spawn handoff the tracker missed —
    observed: t650/t649 both #9-away; the exclusion stranded the original at
    margin −5.7). Letting both hold the player beats stranding one; the
    e2e pairing scores the duplicate honestly.
    """
    by_id = {e.tracklet_id: e for e in evidences}
    relaxed = {tid: set(rivals) for tid, rivals in exclusions.items()}
    for tid, rivals in exclusions.items():
        ev_a = by_id.get(tid)
        if ev_a is None:
            continue
        num_a, conf_a = ev_a.best_number
        if conf_a < min_number_conf:
            continue
        side_a = int(np.argmax(ev_a.team_logp[:2]))
        for rival in rivals:
            ev_b = by_id.get(rival)
            if ev_b is None:
                continue
            num_b, conf_b = ev_b.best_number
            if num_b == num_a and conf_b >= min_number_conf and int(np.argmax(ev_b.team_logp[:2])) == side_a:
                relaxed[tid].discard(rival)
                relaxed[rival].discard(tid)
    return relaxed


def novel_player_plan(candidates, trained_numbers: dict[int, frozenset[int]] | None) -> dict[int, tuple[int, ...]]:
    """Dressed players the crop net does not know under tonight's number.

    ``{player_id: usable alias numbers}``: empty for a player never seen in
    training; for a player who changed number, the numbers he wore in training
    that no dressed teammate wears tonight (a teammate's real number must stay
    his). Players known under their roster number are absent."""
    if not trained_numbers:
        return {}
    worn_tonight: dict[str, set[int]] = {}
    for player in candidates:
        worn_tonight.setdefault(player.team_side, set()).add(player.sweater_number)
    plan: dict[int, tuple[int, ...]] = {}
    for player in candidates:
        seen = trained_numbers.get(int(player.player_id))
        if seen is not None and player.sweater_number in seen:
            continue
        taken = worn_tonight.get(player.team_side, set())
        plan[int(player.player_id)] = tuple(sorted(a for a in (seen or ()) if 0 <= a < 100 and a not in taken))
    return plan


def build_problem(
    evidences: list[TrackletEvidence],
    spans: list[tuple[float, float]],
    roster: GameRoster,
    clock: GameClock | None,
    shifts: ShiftChart | None,
    cfg: AssignConfig,
    exclusions: dict[int, set[int]] | None = None,
    trained_numbers: dict[int, frozenset[int]] | None = None,
) -> _Problem:
    candidates = roster.dressed()
    n, m = len(evidences), len(candidates)
    cost = np.full((n, m + 1), cfg.unknown_cost, dtype=float)
    novel = novel_player_plan(candidates, trained_numbers) if cfg.novel_players else {}
    charted = set()
    if cfg.availability_hard_exclude and clock is not None and clock.valid and shifts is not None:
        charted = {s.player_id for s in shifts.shifts if s.period == clock.period}
    for i, evidence in enumerate(evidences):
        for j, player in enumerate(candidates):
            sweater = player.sweater_number
            c = cfg.w_number * -float(evidence.number_logp[sweater]) if 0 <= sweater < 100 else 20.0
            plan = novel.get(player.player_id)
            rc = 0.0
            if cfg.reader_mode != "off" and evidence.reader_logp is not None and 0 < sweater < 100:
                rc = float(np.clip(-float(evidence.reader_logp[sweater]) - np.log(99.0),
                                   -cfg.reader_cost_clip, cfg.reader_cost_clip))
            if plan is not None:
                alias_c = np.inf
                if cfg.novel_alias:
                    for alias in plan:
                        alias_c = min(alias_c, cfg.w_number * -float(evidence.number_logp[alias]))
                # the cap is the cost of "unknown to the crop net"; the reader moves it down (read his number) or
                # up (read another number). The crop net's own evidence (tonight's number, aliases) still counts.
                cap = cfg.novel_number_cost + (rc if cfg.reader_mode != "off" else 0.0)
                c = min(c, alias_c, cfg.w_number * max(0.0, cap))
            elif cfg.reader_mode == "all":
                c = max(0.0, c + cfg.w_reader * min(rc, cfg.reader_veto_clip))
            c += cfg.w_team * -float(evidence.team_logp[TEAM_SIDE_INDEX[player.team_side]])
            if player.is_goalie:
                c += cfg.w_position * -float(evidence.position_logp[0])
            else:
                skater = np.logaddexp(evidence.position_logp[1], evidence.position_logp[2])
                c += cfg.w_position * -float(skater)
            c += cfg.w_availability * availability_penalty(player, spans[i], clock, shifts, cfg)
            if player.player_id in charted:
                min_outside = availability_min_outside(player, spans[i], clock, shifts, cfg)
                if min_outside is not None and min_outside >= cfg.availability_hard_min_outside_sec:
                    c = float("inf")
            cost[i, j] = c
    if exclusions is not None:
        index_of = {e.tracklet_id: i for i, e in enumerate(evidences)}
        overlaps = [
            {index_of[tid] for tid in exclusions.get(e.tracklet_id, set()) if tid in index_of}
            for e in evidences
        ]
    else:
        overlaps = [
            {k for k in range(n) if k != i and spans[k][0] <= spans[i][1] and spans[i][0] <= spans[k][1]}
            for i in range(n)
        ]
    return _Problem(evidences=evidences, spans=spans, overlaps=overlaps, candidates=candidates, cost=cost)


def _solve_icm(problem: _Problem, cfg: AssignConfig, rng: np.random.Generator) -> np.ndarray:
    """Greedy seed + ICM sweeps. Returns per-tracklet candidate index (m = unknown)."""
    n, m_plus = problem.cost.shape
    m = m_plus - 1
    assign = np.full(n, m, dtype=int)  # start all-unknown

    def blocked(i: int, j: int) -> bool:
        return j < m and any(assign[k] == j for k in problem.overlaps[i])

    def best_for(i: int) -> tuple[int, float, float]:
        order = np.argsort(problem.cost[i])
        best_j, best_c, second_c = m, problem.cost[i, m], np.inf
        found = False
        for j in order:
            if blocked(i, int(j)):
                continue
            if not found:
                best_j, best_c, found = int(j), float(problem.cost[i, j]), True
            else:
                second_c = float(problem.cost[i, j])
                break
        return best_j, best_c, second_c

    # Greedy seed in order of decisiveness (largest unconstrained margin first).
    sorted_costs = np.sort(problem.cost, axis=1)
    decisiveness = sorted_costs[:, 1] - sorted_costs[:, 0]
    for i in np.argsort(-decisiveness):
        j, _, _ = best_for(int(i))
        assign[int(i)] = j

    for _ in range(cfg.icm_passes):
        changed = False
        for i in rng.permutation(n):
            current = assign[int(i)]
            assign[int(i)] = m  # release own claim before re-picking
            j, c, _ = best_for(int(i))
            assign[int(i)] = j
            changed |= j != current
        if not changed:
            break
    return assign


def _swap_repair(problem: _Problem, assign: np.ndarray, cfg: AssignConfig, max_iters: int = 6) -> np.ndarray:
    """2-opt repair for ICM's bad equilibria.

    ICM can settle with a strong claim stranded: a transient holder bumps the
    strong claimant off its candidate mid-sweep, the claimant falls to
    unknown, the holder later releases, and a garbage tracklet grabs the
    freed candidate (its flat-tail cost still beats unknown) — locking the
    strong claimant out (observed: #59 @ 0.90 evidence stranded behind a
    holder whose own evidence said #20). Repair: if reassigning i to its
    best candidate and re-picking the current holder lowers total cost by a
    margin, swap.
    """
    n, m_plus = problem.cost.shape
    m = m_plus - 1

    def best_excluding(k: int, banned: int) -> tuple[int, float]:
        order = np.argsort(problem.cost[k])
        for j in order:
            j = int(j)
            if j == banned:
                continue
            if j < m and any(assign[o] == j for o in problem.overlaps[k] if o != k):
                continue
            return j, float(problem.cost[k, j])
        return m, float(problem.cost[k, m])

    for _ in range(max_iters):
        changed = False
        for i in range(n):
            j_star = int(np.argmin(problem.cost[i, :m])) if m else m
            if int(assign[i]) == j_star:
                continue
            gain = float(problem.cost[i, assign[i]] - problem.cost[i, j_star])
            if gain <= 0:
                continue
            holders = [k for k in problem.overlaps[i] if int(assign[k]) == j_star]
            if not holders:
                assign[i] = j_star
                changed = True
                continue
            if len(holders) > 1:
                continue
            k = holders[0]
            j_alt, c_alt = best_excluding(k, j_star)
            holder_loss = c_alt - float(problem.cost[k, j_star])
            if gain - holder_loss > 0.5:  # clear total-cost improvement
                assign[i] = j_star
                assign[k] = j_alt
                changed = True
        if not changed:
            break
    return assign


def _gallery_discount(problem: _Problem, assign: np.ndarray, cfg: AssignConfig) -> bool:
    """Deposit exemplars from confident tracklets; discount similar candidates."""
    n, m_plus = problem.cost.shape
    m = m_plus - 1
    gallery: dict[int, list[np.ndarray]] = {}
    for i in range(n):
        j = int(assign[i])
        if j >= m:
            continue
        others = np.delete(problem.cost[i], j)
        margin = float(others.min() - problem.cost[i, j])
        if margin >= cfg.gallery_margin:
            gallery.setdefault(j, []).append(problem.evidences[i].embedding)
    if not gallery:
        return False
    for j, embeddings in gallery.items():
        exemplar = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(exemplar)
        if norm < 1e-6:
            continue
        exemplar = exemplar / norm
        for i in range(n):
            similarity = float(np.dot(problem.evidences[i].embedding, exemplar))
            problem.cost[i, j] -= cfg.w_gallery * max(similarity, 0.0)
    return True


def solve(
    evidences: list[TrackletEvidence],
    spans: list[tuple[float, float]],
    roster: GameRoster,
    clock: GameClock | None,
    shifts: ShiftChart | None,
    cfg: AssignConfig | None = None,
    seed: int = 0,
    external_gallery: dict[int, np.ndarray] | None = None,
    exclusions: dict[int, set[int]] | None = None,
    trained_numbers: dict[int, frozenset[int]] | None = None,
) -> list[TrackletAssignment]:
    """``external_gallery``: player_id -> exemplar embedding from earlier
    segments of the same game ("good frames help other parts of the game");
    matching candidates earn a similarity discount before the first solve.
    ``exclusions``: tracklet_id -> rival tracklet_ids (see
    :func:`compute_exclusions`); defaults to plain temporal overlap."""
    cfg = cfg or AssignConfig()
    rng = np.random.default_rng(seed)
    if not evidences:
        return []
    problem = build_problem(evidences, spans, roster, clock, shifts, cfg, exclusions, trained_numbers)
    if external_gallery:
        for j, player in enumerate(problem.candidates):
            exemplar = external_gallery.get(player.player_id)
            if exemplar is None:
                continue
            for i, evidence in enumerate(evidences):
                similarity = float(np.dot(evidence.embedding, exemplar))
                problem.cost[i, j] -= cfg.w_gallery * max(similarity, 0.0)
    assign = _swap_repair(problem, _solve_icm(problem, cfg, rng), cfg)
    if cfg.use_gallery and _gallery_discount(problem, assign, cfg):
        assign = _swap_repair(problem, _solve_icm(problem, cfg, rng), cfg)

    n, m_plus = problem.cost.shape
    m = m_plus - 1
    logits = -problem.cost / cfg.posterior_temperature
    posteriors = np.exp(logits - logits.max(axis=1, keepdims=True))
    posteriors /= posteriors.sum(axis=1, keepdims=True)

    out: list[TrackletAssignment] = []
    for i, evidence in enumerate(evidences):
        j = int(assign[i])
        others = np.delete(problem.cost[i], j)
        margin = float(others.min() - problem.cost[i, j]) if len(others) else 0.0
        if j >= m:
            out.append(
                TrackletAssignment(
                    evidence.tracklet_id, None, confidence=float(posteriors[i, m]), margin=margin,
                    cost=float(problem.cost[i, m]), source="unknown",
                )
            )
        else:
            player = problem.candidates[j]
            out.append(
                TrackletAssignment(
                    evidence.tracklet_id,
                    player.player_id,
                    sweater=player.sweater_number,
                    team_side=player.team_side,
                    confidence=float(posteriors[i, j]),
                    margin=margin,
                    cost=float(problem.cost[i, j]),
                )
            )
    return out
