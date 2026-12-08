import math

import pytest

from proseprobe import (
    SIGNALS,
    extract_features,
    inspect_language,
    score,
    score_features,
)

VARIED = (
    "Rain started before the meeting and nobody had thought to bring an umbrella. "
    "Priya arrived late with a paper cup of coffee she had already finished. "
    "We talked about the deadline for twenty minutes and then we talked around it. "
    "Tom wanted the cheaper plan, though he couldn't say what made it cheaper. "
    "By the end of the hour the whiteboard was full and the room was too warm. "
    "Nobody could remember which of the three plans we'd agreed to. "
    "I wrote the whole thing down on a napkin and read it back to the room. "
    "That's when the argument started again, and it ran until the light went. "
    "Later, in the corridor, the two of them shook hands over the slower plan."
)

REPEATED = (
    "The team met on Monday to plan the release. "
    "The team wrote the plan on a whiteboard in the small room. "
    "The team argued about the order of the work for an hour. "
    "The team agreed to ship the smaller change first. "
    "The team asked the designer to look at the final screen. "
    "The team left the room and went back to the open desks. "
    "The team wrote the notes in the shared document that evening. "
    "The team read the notes again on Tuesday morning before standup. "
    "The team planned to review the release notes with the whole group on Wednesday. "
    "The team counted the open tickets and closed the three that nobody wanted. "
    "The team sent the summary to the manager and waited for an answer."
)

EXTRA = (
    "\n\nThe details live in a snippet and a link.\n\n"
    "```\ninformations = load(\"advices\")\nknowledges = informations\n```\n\n"
    "Run `explain me the informations` and read https://example.org/Z\u00fcrich-notes now.\n"
)

TRANSFERS_IN_PROSE = (
    VARIED + " The informations are late, and the advices arrive after the decision."
)

NON_NATIVE = (
    "Nowadays, many company want to use artificial intelligence for improve their "
    "process. Moreover, managers believe that new tool will reduce cost and also "
    "increase quality of service. Furthermore, workers receive informations about "
    "change very late, therefore they feel confused. Moreover, training is given "
    "only one time, and after that nobody explain me how system must be used in "
    "daily work. In the other hand, some department have good experience, because "
    "their leader discuss about problem with all team before taking decision. "
    "Besides, consultants say that according to me this approach is correct, but "
    "evidences are not strong. Hence, company must prepare better plan, and must "
    "give advices to every employee who use new tool. As a conclusion, artificial "
    "intelligence can help industry, but only when people understand process and "
    "receive support since long time. Nowadays this question is discussed in many "
    "conference, and many researcher try to find answer which satisfy both manager "
    "and worker."
)


def _reading(guard, name):
    return next(reading for reading in guard.readings if reading.name == name)


@pytest.mark.parametrize("signal", SIGNALS, ids=[signal.name for signal in SIGNALS])
def test_a_ramp_clamps_outside_its_endpoints_in_either_direction(signal):
    reach = signal.saturation - signal.threshold
    assert signal.strength_at(signal.threshold + reach / 2.0) == pytest.approx(0.5)
    assert signal.strength_at(signal.saturation + reach) == 1.0
    assert signal.strength_at(signal.threshold - reach) == 0.0


@pytest.mark.parametrize("text", ["", "   \n\n\t "])
def test_a_text_with_no_prose_defers_every_signal_and_says_so(text):
    guard = inspect_language(text)
    assert guard.words == 0
    assert guard.sentences == 0
    assert guard.readings == ()
    assert guard.fired() == ()
    assert guard.strength == 0.0
    assert guard.reliability == 1.0
    assert guard.caution.name == "none"
    assert set(guard.deferred) == {signal.name for signal in SIGNALS}
    assert "given no prose to read" in guard.summary()


def test_a_reading_that_does_not_count_quotes_nothing_and_says_so():
    guard = inspect_language(VARIED)
    assert guard.strength == 0.0
    assert guard.caution.name == "none"
    assert guard.deferred == ()
    assert guard.fired() == ()
    for reading in guard.readings:
        assert reading.evidence == ()
        assert "does not count against the score" in reading.sentence()


def test_repeated_openers_are_the_share_of_sentences_that_reuse_one():
    guard = inspect_language(REPEATED)
    reading = _reading(guard, "repeated_opener_ratio")
    assert reading.value == pytest.approx(1.0 - 1.0 / 11.0)
    assert reading.strength == 1.0
    assert len(reading.evidence) == 2
    assert all(quote.startswith("The team") for quote in reading.evidence)
    assert {fired.name for fired in guard.fired()} == {
        "contraction_rate",
        "repeated_opener_ratio",
    }
    assert guard.caution.name == "slight"


def test_a_sentence_without_word_tokens_is_left_out_of_the_opener_ratio():
    base = inspect_language(REPEATED)
    with_number = inspect_language(REPEATED + " 42.")
    assert with_number.sentences == base.sentences + 1
    assert with_number.words == base.words
    assert _reading(with_number, "repeated_opener_ratio").value == pytest.approx(
        _reading(base, "repeated_opener_ratio").value
    )
    assert with_number.strength == pytest.approx(base.strength)


def test_an_absent_pattern_counts_fully_and_quotes_nothing():
    reading = _reading(inspect_language(NON_NATIVE), "contraction_rate")
    assert reading.value == 0.0
    assert reading.strength == 1.0
    assert reading.evidence == ()
    assert "100% of the way" in reading.sentence()


def test_a_fired_reading_quotes_at_most_two_spans():
    for reading in inspect_language(NON_NATIVE).fired():
        assert len(reading.evidence) <= 2


def test_transfer_patterns_inside_code_and_links_do_not_raise_a_caution():
    in_code = inspect_language(VARIED + EXTRA)
    in_prose = inspect_language(TRANSFERS_IN_PROSE)
    assert _reading(in_code, "transfer_pattern_rate").value == 0.0
    assert _reading(in_prose, "transfer_pattern_rate").strength == 1.0
    assert in_code.strength == 0.0
    assert in_code.strength < in_prose.strength


def test_a_foreign_letter_inside_a_link_is_not_another_orthography():
    masked = inspect_language(VARIED + EXTRA)
    spelled = inspect_language(VARIED + " We read the Z\u00fcrich notes before lunch.")
    assert _reading(masked, "foreign_letter_rate").value == 0.0
    assert _reading(spelled, "foreign_letter_rate").value > 0.0
    assert _reading(spelled, "foreign_letter_rate").evidence


def test_code_and_links_leave_the_guard_and_the_features_one_denominator():
    text = VARIED + EXTRA
    features = extract_features(text)
    protected = int(features.value("protected_word_count"))
    result = score(text)
    assert protected > 0
    assert result.guard.words == features.value("word_count")
    assert any(
        f"{protected} words inside code and URLs" in note for note in result.notes
    )


def test_damping_shrinks_every_shift_by_the_reliability_left():
    damped = score(NON_NATIVE)
    undamped = score_features(extract_features(NON_NATIVE))
    assert damped.guard.strength > 0.0
    plain = {
        contribution.name: contribution.logit_shift
        for contribution in undamped.contributions
    }
    assert plain
    for contribution in damped.contributions:
        expected = plain[contribution.name] * damped.guard.reliability
        assert contribution.logit_shift == pytest.approx(expected, rel=1e-9)
        assert abs(contribution.logit_shift) <= abs(plain[contribution.name])


def test_a_damped_score_still_adds_up_to_its_own_log_odds():
    result = score(NON_NATIVE)
    shifts = [contribution.logit_shift for contribution in result.contributions]
    assert shifts
    assert shifts == sorted(shifts, key=abs, reverse=True)
    assert math.isclose(
        sum(shifts), math.log(result.value / (1.0 - result.value)), abs_tol=1e-6
    )


def test_a_caution_pulls_the_value_toward_the_prior_and_never_past_it():
    damped = score(NON_NATIVE)
    undamped = score_features(extract_features(NON_NATIVE))
    low, high = sorted((0.5, undamped.value))
    assert low <= damped.value <= high
    assert damped.width > undamped.width
    assert damped.guard.reliability < 1.0


def test_an_explicit_guard_reproduces_the_score_taken_from_the_text():
    from_text = score(NON_NATIVE)
    from_features = score_features(
        extract_features(NON_NATIVE), guard=inspect_language(NON_NATIVE)
    )
    assert from_features.value == from_text.value
    assert from_features.interval == from_text.interval
    assert from_features.guard.strength == from_text.guard.strength
    assert from_features.notes == from_text.notes


def test_a_text_too_short_to_measure_still_carries_the_guard_that_ran():
    result = score("Hello there.")
    assert result.value == 0.5
    assert result.contributions == ()
    assert result.guard.words == 2
    assert result.guard.caution.name == "none"
    assert set(result.guard.deferred) == {signal.name for signal in SIGNALS}
    assert result.guard.notes
    for note in result.guard.notes:
        assert note in result.notes
    assert any("prior" in note for note in result.notes)
