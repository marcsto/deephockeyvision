"""The production zone-entry candidate policy and one-to-one time matching.

Moved verbatim from ``deephockeyvision.events.entry_product_eval`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class CandidatePolicy:
    """How a production puck track is turned into claimed zone entries."""

    max_gap_s: float = 2.0
    require_continuous_output: bool = False
    match_tol_s: float = 0.5
    carry_recall_floor: float = 0.90
    name: str = "gap2.0"
    # Opt-in SECOND claim source: blue-line crossings of
    # the solved camera's look-at target, emitted only where the puck source
    # is silent (see events.camera_claims). OFF in the shipped policy.
    camera_source: bool = False
    # Opt-in fast-flight bridge admission: beyond-bracket
    # bridges admitted only with known-distinct, supported endpoint segments
    # and implied speed in the shot window. OFF in the shipped policy —
    # the M3 sweep's CI spans zero (see source_grid.BRIDGE_* constants).
    kinematic_bridges: bool = False
    # Opt-in shot-prior placement: admitted bridges faster than
    # a carry get t = t_before + dist/1200 instead of linear interpolation.
    shot_prior_placement: bool = False
    # Opt-in THIRD claim source (experiment, 2026-08-17):
    # blue-line crossings of the tracked+inferred union series from a
    # prior_inferred / latent_inferred sidecar dir, emitted only where puck
    # AND camera claims are silent (events.inferred_claims). Dev-side only;
    # OFF in the shipped policy.
    inferred_source: bool = False
    # Exit-only sparse-bracket model.  ``apply_policy``
    # checks the candidate direction, so enabling this cannot alter an entry
    # table.  It lives here because entries and exits deliberately share one
    # canonical candidate-policy application path.
    exit_sparse_bridges: bool = False
    # Experimental second-generation exit model: endpoint evidence plus
    # player/camera context.  The final context gate runs in exit_claims,
    # where those streams are available; apply_policy admits its structural
    # candidates so the shared table remains canonical.
    exit_sparse_context: bool = False

    def describe(self) -> str:
        mode = "continuity-guarded" if self.require_continuous_output else "gap-only"
        cam = ", +camera-claims" if self.camera_source else ""
        kin = ", +kinematic-bridges" if self.kinematic_bridges else ""
        sp = ", +shot-prior" if self.shot_prior_placement else ""
        inf = ", +inferred-claims" if self.inferred_source else ""
        exs = ", +exit-sparse-v001" if self.exit_sparse_bridges else ""
        exc = ", +exit-context-v002" if self.exit_sparse_context else ""
        return f"{self.name} ({mode}, max_gap={self.max_gap_s:g}s{cam}{kin}{sp}{inf}{exs}{exc})"


def production_policy() -> CandidatePolicy:
    """The shipped candidate policy. Pairs with ``PRODUCTION_RECIPE``.

    2.0 s and the wide-gap typing stage are ONE change and must not be
    separated (measured 2026-08-01: widening alone is +0.0134 with a CI
    spanning zero; together +0.0790 CI [+0.046, +0.114]).

    Since 2026-08-03 the full stack is the default — camera claims (with
    the jump-continuity, wrong-camera and puck-contradiction guards),
    kinematic bridge admission, shot-prior placement, and the camsource
    typing stage. Dev (2024-25): 0.5606 -> 0.7089 HIGH. Confirmation
    (blind transfer to 2025-26): +0.0807 balanced over the old
    default, CI [+0.039, +0.128], 100% of resamples, dump coverage
    0.529 -> 0.694, carry precision flat — one predeclared bar (absolute
    dump coverage >= 0.75) missed, and the stack was promoted on
    the strength of the primary comparison. The decision and the full
    result table were recorded separately.

    Since 2026-08-19 the inferred source is part of the default (the v003 mixed-training confirmation passed all seven bars,
    paired +0.0476 CI [+0.0174, +0.0812]): prior_inferred sidecar claims
    behind the corroboration vetoes, the F_INFERRED typing recipe,
    trust cameras, season-mixed typing (entry_typing_v002). Reads that
    supply no sidecar dir degrade to the v003 claim set (fail-open).
    """
    return CandidatePolicy(max_gap_s=2.0, camera_source=True,
                           kinematic_bridges=True, shot_prior_placement=True,
                           inferred_source=True,
                           name="gap2.0+stack+inf")


def apply_policy(table: list[dict], policy: CandidatePolicy) -> list[dict]:
    from deephockeyvision.events.production_puck import BRIDGE_SPEED_HI, BRIDGE_SPEED_LO

    def admitted(c) -> bool:
        if c["observation_gap_s"] <= policy.max_gap_s:
            return True
        if policy.exit_sparse_bridges:
            from deephockeyvision.events.exit_sparse_bridge import sparse_exit_bridge_admitted
            if sparse_exit_bridge_admitted(c):
                return True
        if policy.exit_sparse_context:
            from deephockeyvision.events.exit_sparse_context import sparse_exit_context_structural
            if sparse_exit_context_structural(c):
                return True
        return (policy.kinematic_bridges
                and c.get("bridge_seg_ok") is True
                and BRIDGE_SPEED_LO < c.get("implied_speed_in_s", 0.0)
                <= BRIDGE_SPEED_HI)

    keep = [c for c in table if admitted(c)]
    if policy.require_continuous_output:
        keep = [c for c in keep if not c["bridges_output_hole"]]
    if policy.shot_prior_placement:
        # copies, never mutation — the table is bracket-independent and
        # shared across policy sweeps
        keep = [({**c, "t": c["t_shot_prior"]}
                 if c.get("implied_speed_in_s", 0.0) > BRIDGE_SPEED_LO
                 and c.get("t_shot_prior") is not None else c)
                for c in keep]
    return sorted(keep, key=lambda c: c["t"])


_TICK = 10_000                     # quantize to 0.1 ms before matching


def dp_match(truths: list[float], claims: list[float], w: float) -> list[tuple[int, int]]:
    """Exact one-to-one matching: max cardinality, then min total |dt|.

    Deterministic per the M0 contract: times are quantized to 0.1 ms ticks
    before admissibility and cost; |dt| == w is admissible; inputs must be
    sorted ascending. Ties after (cardinality, cost) are broken by a fixed
    forward preference (match > advance truth > advance claim), which yields
    the earliest-truth matching. Returns (truth_index, claim_index) pairs.
    """
    ti = [round(t * _TICK) for t in truths]
    ci = [round(c * _TICK) for c in claims]
    wi = round(w * _TICK)
    n, m = len(ti), len(ci)
    best = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
    choice = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        row, nxt = best[i], best[i + 1]
        for j in range(m - 1, -1, -1):
            opts = []
            d = abs(ci[j] - ti[i])
            if d <= wi:
                b = nxt[j + 1]
                opts.append(((b[0] + 1, b[1] - d), 3))
            opts.append((nxt[j], 1))
            opts.append((row[j + 1], 2))
            opts.sort(key=lambda o: (o[0][0], o[0][1], o[1]), reverse=True)
            row[j], choice[i][j] = opts[0]
    pairs, i, j = [], 0, 0
    while i < n and j < m:
        c = choice[i][j]
        if c == 3:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif c == 1:
            i += 1
        else:
            j += 1
    return pairs
