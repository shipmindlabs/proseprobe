"""How much of a score rests on any single feature.

A point value drawn from sixteen measurements can still be the gift of one of
them. These checks re-score the same text with each calibrated feature left out
in turn and report what the value does without it: how far it moves, which band
it lands in, and how that compares with the shift the scale attributed to it. A
drop that carries the value across a band boundary says the band was that one
measurement's to give.

Every drop is produced by the scale itself from the same measurements with one
reference row removed, so a check cannot disagree with the score it probes, and
nothing here holds a threshold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .calibrate import DEFAULT_CONFIDENCE, Band, Score, score_features
from .features import FeatureSet, extract_features
from .guard import Guard, inspect_language
from .reference import REFERENCES, Reference

__all__ = ["Drop", "Sensitivity", "sensitivity", "sensitivity_features"]


@dataclass(frozen=True, slots=True)
class Drop:
    """The score the same text gets with one calibrated feature left out."""

    name: str
    value: float
    low: float
    high: float
    band: Band
    delta: float
    logit_shift: float
    moved_band: bool

    @property
    def interval(self) -> tuple[float, float]:
        """The interval of the score taken without this feature."""
        return (self.low, self.high)

    def sentence(self) -> str:
        """The score without this feature, and where it lands, as one line."""
        landing = (
            f"the band becomes '{self.band.name}'"
            if self.moved_band
            else f"still in band '{self.band.name}'"
        )
        return (
            f"Without {self.name} the score is {self.value:.2f} ({self.delta:+.2f}, "
            f"interval {self.low:.2f} to {self.high:.2f}): {landing}."
        )


@dataclass(frozen=True, slots=True)
class Sensitivity:
    """A score and what becomes of it when one feature at a time is removed."""

    baseline: Score
    drops: tuple[Drop, ...]

    @property
    def largest(self) -> Drop | None:
        """The omission that moves the value furthest, if there is one."""
        return self.drops[0] if self.drops else None

    @property
    def widest_move(self) -> float:
        """How far a single omission can take the point value."""
        return abs(self.drops[0].delta) if self.drops else 0.0

    def decisive(self) -> tuple[Drop, ...]:
        """The omissions that change the band, largest move first."""
        return tuple(drop for drop in self.drops if drop.moved_band)

    def summary(self) -> str:
        """One line: how many features were checked and what dropping one does."""
        if not self.drops:
            return "Leave-one-out: nothing to leave out, no calibrated feature was measured."
        decisive = self.decisive()
        line = (
            f"Leave-one-out over {len(self.drops)} measured features: dropping one moves "
            f"{self.baseline.value:.2f} by at most {self.widest_move:.2f} "
            f"({self.drops[0].name})"
        )
        if decisive:
            return line + f", and {len(decisive)} of them change the band."
        return line + ", and none of them changes the band."

    def notes(self) -> tuple[str, ...]:
        """What the check can and cannot be read as, in plain sentences."""
        if not self.drops:
            return ("The scale reported its prior, so there is no measurement to leave out.",)
        collected = [
            "Each line is a score in its own right: the same text and the same tables with "
            "one reference row removed, so the interval moves with the point value."
        ]
        decisive = self.decisive()
        if decisive:
            collected.append(
                "The band rests on single measurements ("
                + ", ".join(drop.name for drop in decisive)
                + "), so read the interval rather than the point value."
            )
        else:
            collected.append(
                "No single feature carries the band; the point value is the agreement of "
                "the measurements that were taken."
            )
        if len(self.drops) == 1:
            collected.append(
                "Only one feature was calibrated on this text, so leaving it out returns the "
                "prior of 0.50 across the whole scale."
            )
        return tuple(collected)

    def text(self) -> str:
        """The whole check as plain text: the summary, every drop, the notes."""
        lines = [self.summary()]
        lines.extend(drop.sentence() for drop in self.drops)
        lines.extend(self.notes())
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.text()


def sensitivity(
    text: str,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    references: Sequence[Reference] = REFERENCES,
) -> Sensitivity:
    """Score ``text`` against ``references``, then again with each row left out."""
    return sensitivity_features(
        extract_features(text),
        confidence=confidence,
        guard=inspect_language(text),
        references=references,
    )


def sensitivity_features(
    features: FeatureSet,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    guard: Guard | None = None,
    references: Sequence[Reference] = REFERENCES,
) -> Sensitivity:
    """Check an already measured ``FeatureSet`` one row of ``references`` at a time."""
    baseline = score_features(
        features, confidence=confidence, guard=guard, references=references
    )
    collected: list[Drop] = []
    for contribution in baseline.contributions:
        kept = tuple(row for row in references if row.feature != contribution.name)
        without = score_features(features, confidence=confidence, guard=guard, references=kept)
        collected.append(
            Drop(
                name=contribution.name,
                value=without.value,
                low=without.low,
                high=without.high,
                band=without.band,
                delta=without.value - baseline.value,
                logit_shift=contribution.logit_shift,
                moved_band=without.band.name != baseline.band.name,
            )
        )
    collected.sort(key=lambda drop: -abs(drop.delta))
    return Sensitivity(baseline=baseline, drops=tuple(collected))
