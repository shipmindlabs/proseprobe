from proseprobe import explain, score

BURSTY = (
    "Yes. The argument, which had been rehearsed for weeks in rooms that smelled "
    "of old coffee and older ambition, collapsed the moment anyone asked it a "
    "plain question about the data. Odd. Nobody minded much."
)


def test_a_limit_of_zero_keeps_no_reason_and_counts_them_all():
    result = score(BURSTY)
    explanation = explain(result, limit=0)
    assert explanation.reasons == ()
    assert explanation.omitted == len(result.contributions)
    assert explanation.omitted > 0
    assert f"{explanation.omitted} smaller shifts" in explanation.text()
    assert explanation.text().startswith(result.summary())


def test_a_limit_beyond_the_contributions_omits_nothing():
    result = score(BURSTY)
    explanation = explain(result, limit=len(result.contributions) + 10)
    assert len(explanation.reasons) == len(result.contributions)
    assert explanation.omitted == 0
    assert "smaller shifts" not in explanation.text()


def test_shares_stay_measured_against_the_whole_movement():
    result = score(BURSTY)
    whole = explain(result)
    trimmed = explain(result, limit=2)
    assert [reason.share for reason in trimmed.reasons] == [
        reason.share for reason in whole.reasons[:2]
    ]
    assert sum(reason.share for reason in trimmed.reasons) < 1.0


def test_a_short_excerpt_limit_still_quotes_the_prose():
    collapsed = " ".join(BURSTY.split())
    quoted = [reason for reason in explain(score(BURSTY), excerpt_limit=24).reasons if reason.excerpt]
    assert quoted
    for reason in quoted:
        assert len(reason.excerpt) <= 24
        assert reason.excerpt.rstrip("\u2026") in collapsed


def test_a_shift_of_nothing_pulls_toward_neither_reference():
    for reason in explain(score(BURSTY)).reasons:
        if reason.logit_shift:
            assert reason.direction in reason.sentence()
        else:
            assert "pulling toward neither reference" in reason.sentence()
