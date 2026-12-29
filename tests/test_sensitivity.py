from proseprobe import (
    REFERENCES,
    UNEXAMINED,
    extract_features,
    inspect_language,
    score,
    score_features,
    sensitivity,
    sensitivity_features,
)

MACHINE = (
    "Remote work has reshaped the way modern organizations operate. Over the past "
    "several years, companies of all sizes have adopted distributed models, and the "
    "results have been largely positive. Furthermore, employees consistently report "
    "higher levels of satisfaction when they are given greater control over their own "
    "schedules. However, this shift also introduces a number of challenges that "
    "leaders must carefully consider. One of the primary benefits of remote work is "
    "increased flexibility. Employees are able to structure their days around periods "
    "of peak productivity, which can lead to higher quality output over time. "
    "Additionally, organizations can draw from a considerably wider talent pool, since "
    "geographic constraints no longer limit hiring decisions."
)


def test_the_baseline_is_the_score_itself():
    checked = sensitivity(MACHINE)
    plain = score(MACHINE)
    assert checked.baseline.value == plain.value
    assert checked.baseline.interval == plain.interval
    assert checked.baseline.band.name == plain.band.name
    assert checked.baseline.notes == plain.notes


def test_one_drop_per_measured_feature():
    checked = sensitivity(MACHINE)
    assert checked.drops
    assert len(checked.drops) == len(checked.baseline.contributions)
    assert {drop.name for drop in checked.drops} == {
        contribution.name for contribution in checked.baseline.contributions
    }


def test_drops_are_ordered_by_how_far_they_move_the_value():
    moves = [abs(drop.delta) for drop in sensitivity(MACHINE).drops]
    assert moves == sorted(moves, reverse=True)


def test_each_drop_is_the_score_without_that_reference_row():
    checked = sensitivity(MACHINE)
    features = extract_features(MACHINE)
    language = inspect_language(MACHINE)
    shifts = {item.name: item.logit_shift for item in checked.baseline.contributions}
    for drop in checked.drops:
        kept = tuple(row for row in REFERENCES if row.feature != drop.name)
        without = score_features(features, guard=language, references=kept)
        assert drop.value == without.value
        assert drop.interval == without.interval
        assert drop.band.name == without.band.name
        assert drop.delta == without.value - checked.baseline.value
        assert drop.logit_shift == shifts[drop.name]


def test_a_moved_band_is_a_band_that_differs_from_the_baseline():
    checked = sensitivity(MACHINE)
    for drop in checked.drops:
        assert drop.moved_band == (drop.band.name != checked.baseline.band.name)
        assert drop.moved_band == ("the band becomes" in drop.sentence())
    assert checked.decisive() == tuple(drop for drop in checked.drops if drop.moved_band)


def test_the_widest_move_is_the_largest_drop():
    checked = sensitivity(MACHINE)
    assert checked.largest is checked.drops[0]
    assert checked.widest_move == max(abs(drop.delta) for drop in checked.drops)
    assert f"{checked.widest_move:.2f}" in checked.summary()
    assert checked.drops[0].name in checked.summary()


def test_the_text_carries_the_summary_every_drop_and_the_notes():
    checked = sensitivity(MACHINE)
    rendered = checked.text()
    assert rendered.startswith(checked.summary())
    for drop in checked.drops:
        assert drop.sentence() in rendered
    for note in checked.notes():
        assert note in rendered
    assert str(checked) == rendered


def test_nothing_to_leave_out_when_no_feature_was_calibrated():
    checked = sensitivity("Yes.")
    assert checked.drops == ()
    assert checked.baseline.value == 0.5
    assert checked.largest is None
    assert checked.widest_move == 0.0
    assert "nothing to leave out" in checked.summary()
    assert checked.notes() == (
        "The scale reported its prior, so there is no measurement to leave out.",
    )


def test_measured_features_can_be_checked_without_the_prose():
    checked = sensitivity_features(extract_features(MACHINE))
    assert checked.baseline.guard is UNEXAMINED
    assert checked.drops


def test_a_reference_subset_scores_only_those_features():
    features = extract_features(MACHINE)
    kept = tuple(row for row in REFERENCES if row.feature in {"burstiness", "comma_rate"})
    result = score_features(features, references=kept)
    assert {item.name for item in result.contributions} == {"burstiness", "comma_rate"}


def test_the_check_runs_against_the_table_it_is_given():
    features = extract_features(MACHINE)
    kept = tuple(row for row in REFERENCES if row.feature in {"burstiness", "comma_rate"})
    checked = sensitivity_features(features, references=kept)
    assert checked.baseline.value == score_features(features, references=kept).value
    assert len(checked.drops) == 2
    assert {drop.name for drop in checked.drops} == {"burstiness", "comma_rate"}
    for drop in checked.drops:
        other = tuple(row for row in kept if row.feature != drop.name)
        assert len(other) == 1
        assert drop.value == score_features(features, references=other).value


def test_the_bundled_table_is_the_default():
    assert sensitivity(MACHINE).drops == sensitivity(MACHINE, references=REFERENCES).drops


def test_leaving_out_the_only_calibrated_feature_returns_the_prior():
    features = extract_features(MACHINE)
    kept = tuple(row for row in REFERENCES if row.feature == "burstiness")
    checked = sensitivity_features(features)
    single = score_features(features, references=kept)
    assert len(single.contributions) == 1
    assert len(checked.drops) > 1
