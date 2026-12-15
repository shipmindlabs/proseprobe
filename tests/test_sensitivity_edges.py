import math

from proseprobe import (
    BANDS,
    REFERENCES,
    UNEXAMINED,
    Drop,
    Sensitivity,
    extract_features,
    inspect_language,
    score_features,
    sensitivity,
    sensitivity_features,
)

BURSTY = (
    "Yes. The argument, which had been rehearsed for weeks in rooms that smelled "
    "of old coffee and older ambition, collapsed the moment anyone asked it a "
    "plain question about the data. Odd. Nobody minded much."
)


def test_a_prior_has_nothing_to_leave_out():
    checked = sensitivity("Hello there.")
    assert checked.baseline.value == 0.5
    assert checked.drops == ()
    assert checked.largest is None
    assert checked.widest_move == 0.0
    assert checked.decisive() == ()
    assert "nothing to leave out" in checked.summary()
    assert checked.notes() == (
        "The scale reported its prior, so there is no measurement to leave out.",
    )
    assert str(checked) == checked.text()
    assert checked.text().splitlines() == [checked.summary(), *checked.notes()]


def test_an_empty_text_has_nothing_to_leave_out():
    checked = sensitivity("")
    assert checked.drops == ()
    assert checked.widest_move == 0.0


def test_every_drop_is_the_score_taken_without_that_feature():
    checked = sensitivity(BURSTY)
    features = extract_features(BURSTY)
    language = inspect_language(BURSTY)
    assert checked.drops
    for drop in checked.drops:
        kept = tuple(row for row in REFERENCES if row.feature != drop.name)
        without = score_features(features, guard=language, references=kept)
        assert drop.value == without.value
        assert drop.interval == (without.low, without.high)
        assert drop.band.name == without.band.name
        assert math.isclose(
            drop.delta, without.value - checked.baseline.value, abs_tol=1e-12
        )
        assert drop.moved_band == (drop.band.name != checked.baseline.band.name)
        assert 0.0 <= drop.low <= drop.value <= drop.high <= 1.0


def test_one_drop_per_measured_feature_largest_move_first():
    checked = sensitivity(BURSTY)
    names = [drop.name for drop in checked.drops]
    assert sorted(names) == sorted(
        contribution.name for contribution in checked.baseline.contributions
    )
    moves = [abs(drop.delta) for drop in checked.drops]
    assert moves == sorted(moves, reverse=True)
    assert checked.widest_move == moves[0]
    assert checked.largest is checked.drops[0]


def test_a_drop_reports_the_shift_the_scale_already_attributed():
    checked = sensitivity(BURSTY)
    assert {drop.name: drop.logit_shift for drop in checked.drops} == {
        contribution.name: contribution.logit_shift
        for contribution in checked.baseline.contributions
    }


def test_the_decisive_drops_are_the_ones_that_change_the_band():
    checked = sensitivity(BURSTY)
    decisive = checked.decisive()
    assert list(decisive) == [drop for drop in checked.drops if drop.moved_band]
    notes = " ".join(checked.notes())
    if decisive:
        assert f"{len(decisive)} of them change the band" in checked.summary()
        assert "rests on single measurements" in notes
    else:
        assert "none of them changes the band" in checked.summary()
        assert "No single feature carries the band" in notes


def test_the_whole_check_renders_as_the_summary_the_drops_and_the_notes():
    checked = sensitivity(BURSTY)
    lines = checked.text().splitlines()
    notes = list(checked.notes())
    assert lines[0] == checked.summary()
    assert lines[1 : 1 + len(checked.drops)] == [
        drop.sentence() for drop in checked.drops
    ]
    assert lines[len(lines) - len(notes) :] == notes


def test_a_wider_confidence_widens_every_drop_without_moving_it():
    tight = {drop.name: drop for drop in sensitivity(BURSTY, confidence=0.8).drops}
    wide = {drop.name: drop for drop in sensitivity(BURSTY, confidence=0.99).drops}
    assert tight and tight.keys() == wide.keys()
    for name, drop in tight.items():
        assert wide[name].value == drop.value
        assert wide[name].high - wide[name].low >= drop.high - drop.low
    assert sensitivity(BURSTY, confidence=0.8).baseline.confidence == 0.8


def test_a_feature_set_is_checked_with_the_guard_unexamined():
    features = extract_features(BURSTY)
    checked = sensitivity_features(features)
    assert checked.baseline.guard is UNEXAMINED
    assert checked.baseline.value == score_features(features).value
    assert [drop.name for drop in checked.drops] == [
        contribution.name for contribution in checked.baseline.contributions
    ] or sorted(drop.name for drop in checked.drops) == sorted(
        contribution.name for contribution in checked.baseline.contributions
    )


def test_a_single_measured_feature_says_that_leaving_it_out_returns_the_prior():
    baseline = sensitivity(BURSTY).baseline
    only = Drop(
        name="burstiness",
        value=0.5,
        low=0.0,
        high=1.0,
        band=BANDS[2],
        delta=0.5 - baseline.value,
        logit_shift=0.3,
        moved_band=True,
    )
    checked = Sensitivity(baseline=baseline, drops=(only,))
    notes = checked.notes()
    assert any("Only one feature was calibrated" in note for note in notes)
    assert any("rests on single measurements" in note for note in notes)
    assert checked.decisive() == (only,)
    assert checked.widest_move == abs(only.delta)
    assert only.interval == (0.0, 1.0)
    assert "Without burstiness the score is 0.50" in only.sentence()
    assert "the band becomes 'middle'" in only.sentence()
    assert checked.text().endswith(notes[-1])


def test_a_drop_that_stays_in_its_band_says_so():
    staying = Drop(
        name="comma_rate",
        value=0.42,
        low=0.20,
        high=0.60,
        band=BANDS[2],
        delta=-0.03,
        logit_shift=-0.1,
        moved_band=False,
    )
    assert "still in band 'middle'" in staying.sentence()
    assert "(-0.03, interval 0.20 to 0.60)" in staying.sentence()
