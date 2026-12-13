"""Tuning values, grouped as named defaults.

Every default below was used in the two original tools this library was cut out of.
Where a value was measured or chosen from a measurement, the comment says so;
the rest are the original hand-set values. The README ("Design decisions") has the background.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TurnConfig:
    """Find the target speaker's turns inside long, mixed recordings (conversations, calls).

    Each speech region is cut into short windows; every window is scored against the profile,
    the scores are corrected using the rest of the recording, and runs of target windows
    become segments.
    """

    # --- windows
    window: float = 1.5
    """Window length in seconds for one speaker embedding."""
    hop: float = 0.75
    """Window step in seconds."""
    min_region: float = 0.5
    """Speech regions shorter than this are not scored."""

    # --- decision threshold
    threshold: float | None = None
    """Cosine similarity at which a window counts as the target. ``None`` uses ``profile.threshold``."""

    # --- adapt the profile to this recording
    anchor_margin: float = 0.1
    """Windows with raw similarity >= threshold + this are 'certainly the target' (anchors)."""
    min_anchor: int = 20
    """With fewer anchors than this, the profile alone is used."""

    # --- voice groups inside the recording
    use_groups: bool = True
    candidate_margin: float = 0.25
    """Windows below threshold - this are treated as clearly someone else and never clustered."""
    group_distance: float = 0.7
    """Cosine distance for average-linkage clustering. Lower it (0.6) if two people end up in one group."""
    group_owner_similarity: float = 0.75
    """A group whose mean voice has at least this similarity to the profile is the target's group.
    In the original tool, group means came out near 0.95 for the target and near 0.65 for a
    similar-sounding partner."""
    group_band: float = 0.12
    """Windows within threshold +/- this are pulled to their group's decision."""
    group_min_size: int = 10
    """Groups with fewer windows are ignored."""
    group_max_windows: int = 5000
    """Cluster at most this many windows (random subset); the rest join the nearest group."""
    group_join_similarity: float = 0.3
    """A window joins its nearest group only if its similarity to the group mean is at least this."""

    # --- per-recording classifier (target vs. other groups)
    use_discriminator: bool = True
    disc_min_other: int = 150
    """Train only when the other-voice groups have at least this many windows ..."""
    disc_min_other_frac: float = 0.05
    """... and at least this fraction of the grouped windows (skips solo recordings)."""
    disc_min_anchor: int = 50
    """Train only with at least this many anchor windows."""
    disc_spread: float = 0.2
    """The classifier probability p is mapped to threshold + spread * 2 * (p - 0.5)."""

    # --- short utterances vote as one
    vote_max_region: float = 8.0
    """Speech regions up to this long are assumed to be one speaker; their windows vote together."""

    # --- smoothing
    smooth_k: int = 2
    """Median over the k windows on each side, inside the same speech region only."""
    smooth_max_dist: float = 2.0
    """Neighbours farther than this (seconds, centre to centre) are not used."""

    # --- segments
    max_gap: float = 1.0
    """Join target spans separated by less than this."""
    min_length: float = 1.5
    """Drop segments shorter than this."""
    max_length: float = 120.0
    """Split longer segments at the quietest point in their second half."""
    pad: float = 0.3
    """Seconds added before and after each segment (not at split points)."""

    seed: int = 0


@dataclass(frozen=True)
class UtteranceConfig:
    """Keep whole utterances that are entirely the target speaker (for building clean clip sets).

    Each speech region is judged as a whole; an utterance is kept only when its overall
    similarity is high *and* none of its short windows is low. The second check drops
    utterances where two people overlap.
    """

    # --- utterances
    merge_gap: float = 0.3
    """Join speech regions separated by less than this."""
    split_min: float = 1.5
    split_max: float = 15.0
    """Regions longer than split_max are cut at energy valleys into pieces of split_min..split_max."""
    pad: float = 0.1
    """Seconds added before and after each utterance (before embedding)."""
    min_length: float = 1.0
    max_length: float = 20.0

    # --- windows used for the mixed-speech check
    window: float = 1.5
    hop: float = 0.75

    # --- thresholds (chosen in the original tool's test: 3 TTS voices, BGM at 6 dB)
    threshold: float = 0.45
    """Minimum whole-utterance similarity to the (re-centred) profile."""
    window_min_threshold: float = 0.25
    """Minimum similarity of the lowest window inside the utterance. In that test, utterances
    where two people overlapped had a lowest window of 0.079-0.193."""

    # --- re-centre the profile on this recording
    recenter_top: float = 0.5
    """After a first pass, the top this fraction of kept utterances form a new centroid."""
    recenter_min: int = 3
