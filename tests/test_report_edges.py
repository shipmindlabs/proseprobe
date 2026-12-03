import dataclasses
import json
import math

from proseprobe import (
    calibration_fingerprint,
    extract_features,
    guard,
    report,
    report_score,
    score,
    split_words,
)

EVEN = (
    "The system works well. The system runs fast. The system stays calm. "
    "The system holds up. The system scales out."
)
BURSTY = (
    "Yes. The argument, which had been rehearsed for weeks in rooms that smelled "
    "of old coffee and older ambition, collapsed the moment anyone asked it a "
    "plain question about the data. Odd. Nobody minded much."
)
WITH_CODE = "Intro line here.\n\n```\nalpha beta\n"


def _numbers(node):
    if isinstance(node, bool):
        return []
    if isinstance(node, (int, float)):
        return [node]
    if isinstance(node, dict):
        return [found for value in node.values() for found in _numbers(value)]
    if isinstance(node, list):
        return [found for value in node for found in _numbers(value)]
    return []


def test_every_number_in_a_report_is_finite_and_rounded():
    numbers = _numbers(report(BURSTY, name="bursty.txt"))
    assert numbers
    for number in numbers:
        assert math.isfinite(number)
        assert number == round(number, 6)


def test_a_report_without_a_name_still_carries_the_keys():
    payload = report(EVEN)
    assert payload["name"] == ""
    assert payload["path"] == ""
    assert payload["words"] == len(split_words(EVEN))


def test_a_score_rendered_on_its_own_counts_no_words_unless_told():
    assert report_score(score(EVEN))["words"] == 0


def test_the_reported_word_count_is_the_tokens_in_the_text():
    payload = report(WITH_CODE)
    assert payload["words"] == len(split_words(WITH_CODE))
    assert payload["words"] > extract_features(WITH_CODE).value("word_count")


def test_the_calibration_block_does_not_depend_on_the_text():
    assert report(EVEN)["calibration"] == report(BURSTY)["calibration"]
    assert report("")["calibration"]["fingerprint"] == calibration_fingerprint()


def test_a_moved_guard_table_changes_the_fingerprint(monkeypatch):
    before = calibration_fingerprint()
    first = guard.SIGNALS[0]
    altered = (dataclasses.replace(first, weight=first.weight + 0.1),) + guard.SIGNALS[1:]
    monkeypatch.setattr("proseprobe.guard.SIGNALS", altered)
    assert calibration_fingerprint() != before
    assert report(EVEN)["calibration"]["fingerprint"] == calibration_fingerprint()


def test_a_report_survives_a_json_round_trip_with_its_quotes_intact():
    payload = report(BURSTY)
    rendered = json.dumps(payload, ensure_ascii=False)
    assert json.loads(rendered) == payload
    assert "\u201c" in rendered
