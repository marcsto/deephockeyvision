"""Which sweater colour is which team, decided from numbers instead of colour.

The crop net's home/away head (and npclf_v1's) learned an APPEARANCE rule:
dark sweater = home, white = away, the league convention. It breaks two ways,
both measured on 2026-27 full games:

* **reversed** - the home team wears white (2026-27 "Hometown Remix" nights:
  2026020237, Montreal in white against Winnipeg). Every label flips, naming
  then picks the opponent with the same sweater number (Danault #24 came out
  as Fleury #24), and the join's reversal check cannot see it because the
  identity engine's side came from the same flipped head;
* **inseparable** - both teams wear colour (2026020251: 92% of player tracks
  labelled "home"). The head carries no team information at all.

Numbers do not depend on colour. When a tracklet clearly reads #N and, at its
game time, the shift chart puts a #N on the ice for exactly one team, that
tracklet's team is known. Counting those against the head's verdict per game
(or per clip) says whether the head is right, reversed, or blind:

* ``normal`` - leave the evidence alone;
* ``reversed`` - swap the home/away columns of every tracklet's team evidence;
* ``inseparable`` - the head calls one side for nearly every player tracklet:
  flatten home/away to equal evidence, so numbers, the shift chart and the
  gallery decide (the ref / bench / camera columns are untouched: the
  non-player veto still needs them);
* ``undecided`` - too few votes; treated as normal.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

# The production rule:
#   "off"   - team evidence as the heads give it, and the join only undoes a
#             wholesale reversal of the track labels;
#   "join"  - the join also reads the track labels as BLIND (both teams in
#             colour) and takes each track's team from its name
#             (tracking.game_tracks.team_label_verdict); identity is untouched;
#   "votes" - "join" plus the identity-side check in this module, flattening or
#             swapping the crop net's home/away colour head when sweater numbers
#             plus the shift chart prove it is blind or reversed (e.g. home team
#             wearing white).
# "votes" PROMOTED 2026-12-08; "join" / "off" = rollbacks.
TEAM_MODE_RULE = "votes"
RULES = ("off", "join", "votes")


def identity_rule(rule: str | None = None) -> str:
    """The part of a rule that changes identity output: only "votes" touches it.
    Identity made under "off" is identical under "join" (only the join differs)."""
    rule = TEAM_MODE_RULE if rule is None else rule
    return "votes" if rule == "votes" else "off"
MODES = ("normal", "reversed", "inseparable", "undecided")


@dataclass(frozen=True)
class TeamModeConfig:
    min_number_prob: float = 0.8    # a tracklet's number must be this clear to vote
    min_reader_prob: float = 0.9    # ... or the digit reader this sure (players the net never saw)
    min_head_prob: float = 0.7      # the head's home/away verdict must be this clear to be compared
    on_ice_slack_sec: float = 2.0   # shift-boundary slack when asking who is on the ice
    min_votes: int = 6              # fewer decisive votes -> undecided
    reversal_ratio: float = 3.0     # disagree >= ratio * agree -> reversed (agree >= ratio * disagree -> normal)
    dominance: float = 0.85         # the head calls one side for this share of player tracklets -> inseparable
    min_dominance_tracklets: int = 20


DEFAULT_CONFIG = TeamModeConfig()


def tracklet_number(evidence, cfg: TeamModeConfig = DEFAULT_CONFIG) -> int | None:
    """The tracklet's sweater number when the crop net (or the digit reader) is sure of it."""
    number, prob = evidence.best_number
    if prob >= cfg.min_number_prob:
        return int(number)
    reader = getattr(evidence, "reader_logp", None)
    if reader is not None:
        k = int(np.argmax(reader))
        if float(np.exp(reader[k])) >= cfg.min_reader_prob:
            return k
    return None


def head_side(evidence) -> tuple[str, float]:
    """The head's home/away verdict and its share of the home+away mass."""
    probs = np.exp(np.asarray(evidence.team_logp[:2], dtype=float))
    total = float(probs.sum()) or 1.0
    side = "home" if probs[0] >= probs[1] else "away"
    return side, float(probs.max()) / total


def team_votes(evidences, spans, roster, clock, shifts, cfg: TeamModeConfig = DEFAULT_CONFIG) -> Counter:
    """Agree / disagree counts between the head and number-plus-shift-chart truth."""
    votes: Counter = Counter()
    by_number: dict[int, list] = {}
    for player in roster.players.values():
        by_number.setdefault(int(player.sweater_number), []).append(player)
    clock_ok = clock is not None and getattr(clock, "valid", True) and shifts is not None
    for evidence, span in zip(evidences, spans):
        side, share = head_side(evidence)
        votes["tracklets"] += 1
        votes[f"head_{side}"] += 1
        if not clock_ok or share < cfg.min_head_prob:
            continue
        number = tracklet_number(evidence, cfg)
        if number is None:
            continue
        elapsed = clock.elapsed_at(0.5 * (float(span[0]) + float(span[1])))
        if elapsed is None:
            continue
        on_ice = shifts.player_ids_on_ice(clock.period, float(elapsed), slack_sec=cfg.on_ice_slack_sec)
        sides = {p.team_side for p in by_number.get(number, []) if p.player_id in on_ice}
        if len(sides) != 1:
            votes["unresolved"] += 1
            continue
        votes["agree" if sides.pop() == side else "disagree"] += 1
    return votes


def decide(votes: Counter, cfg: TeamModeConfig = DEFAULT_CONFIG) -> str:
    tracklets = votes.get("tracklets", 0)
    if tracklets >= cfg.min_dominance_tracklets:
        top = max(votes.get("head_home", 0), votes.get("head_away", 0))
        if top >= cfg.dominance * tracklets:
            return "inseparable"
    agree, disagree = votes.get("agree", 0), votes.get("disagree", 0)
    if agree + disagree < cfg.min_votes:
        return "undecided"
    if disagree >= cfg.reversal_ratio * agree:
        return "reversed"
    if agree >= cfg.reversal_ratio * disagree:
        return "normal"
    return "inseparable"


def apply_team_mode(evidences, mode: str) -> int:
    """Rewrite the home/away columns of each tracklet's team evidence in place."""
    if mode not in ("reversed", "inseparable"):
        return 0
    changed = 0
    for evidence in evidences:
        logp = np.asarray(evidence.team_logp, dtype=float).copy()
        if mode == "reversed":
            logp[0], logp[1] = logp[1], logp[0]
        else:
            mean = float(np.logaddexp(logp[0], logp[1]) - np.log(2.0))
            logp[0] = logp[1] = mean
        evidence.team_logp = logp
        changed += 1
    return changed


def resolve(evidences, spans, roster, clock, shifts, *, rule: str | None = None,
            prior: Counter | None = None, cfg: TeamModeConfig = DEFAULT_CONFIG) -> dict:
    """Decide and apply the team mode for one batch of evidence.

    ``prior`` carries votes already counted elsewhere in the same game (earlier
    segments): the sweater choice is fixed for a game, so the decision pools
    them. Returns the record stored with the identity output.
    """
    rule = TEAM_MODE_RULE if rule is None else rule
    if rule not in RULES:
        raise ValueError(f"unknown team mode rule: {rule!r}")
    local = team_votes(evidences, spans, roster, clock, shifts, cfg)
    pooled = Counter(prior or {}) + local
    mode = decide(pooled, cfg) if rule == "votes" else "normal"  # "join" leaves identity alone
    applied = apply_team_mode(evidences, mode) if rule == "votes" else 0
    return {"rule": rule, "mode": mode, "votes": dict(local), "pooled_votes": dict(pooled),
            "tracklets_changed": applied, "config": asdict(cfg)}
