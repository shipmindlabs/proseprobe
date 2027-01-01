import pytest

from proseprobe import (
    extract_features,
    report,
    score,
    score_documents,
    score_features,
    score_paths,
)
from proseprobe.cli import main

BURSTY = (
    "Yes. The argument, which had been rehearsed for weeks in rooms that smelled "
    "of old coffee and older ambition, collapsed the moment anyone asked it a "
    "plain question about the data. Odd. Nobody minded much."
)
REFUSAL = "between 0 and 1, exclusive"
NARROWEST = 1e-6
WIDEST = 1.0 - 1e-6


@pytest.mark.parametrize("confidence", [float("inf"), float("-inf"), -0.0, 0, 1, 95])
def test_infinities_signed_zero_and_whole_numbers_are_refused(confidence):
    with pytest.raises(ValueError, match=REFUSAL):
        score(BURSTY, confidence=confidence)


@pytest.mark.parametrize("confidence", [NARROWEST, WIDEST])
def test_a_level_just_inside_either_end_is_scored(confidence):
    result = score(BURSTY, confidence=confidence)
    assert result.confidence == confidence
    assert result.contributions
    assert 0.0 <= result.low <= result.value <= result.high <= 1.0


def test_the_level_moves_the_interval_and_never_the_point_value():
    narrow = score(BURSTY, confidence=NARROWEST)
    default = score(BURSTY)
    wide = score(BURSTY, confidence=WIDEST)
    assert narrow.value == default.value == wide.value
    assert narrow.width < default.width < wide.width


def test_a_level_is_refused_even_when_no_reference_row_is_given():
    with pytest.raises(ValueError, match=REFUSAL):
        score_features(extract_features(BURSTY), confidence=1.0, references=())


@pytest.mark.parametrize("text", [BURSTY, ""])
@pytest.mark.parametrize("confidence", [0.0, 1.0, float("nan")])
def test_a_report_refuses_the_level_the_score_refuses(text, confidence):
    with pytest.raises(ValueError, match=REFUSAL):
        report(text, confidence=confidence)


def test_a_batch_of_documents_refuses_the_level():
    with pytest.raises(ValueError, match=REFUSAL):
        score_documents([("bursty.txt", BURSTY)], confidence=1.5)


def test_a_refused_level_is_not_mistaken_for_an_unreadable_file(tmp_path):
    path = tmp_path / "bursty.txt"
    path.write_text(BURSTY, encoding="utf-8")
    with pytest.raises(ValueError, match=REFUSAL):
        score_paths([path], confidence=1.5)


@pytest.mark.parametrize("level", ["nan", "inf", "-inf", "-0.5"])
def test_the_command_line_refuses_levels_that_parse_as_numbers(tmp_path, capsys, level):
    path = tmp_path / "bursty.txt"
    path.write_text(BURSTY, encoding="utf-8")
    with pytest.raises(SystemExit) as refused:
        main([str(path), f"--confidence={level}"])
    assert refused.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "between 0 and 1" in captured.err
