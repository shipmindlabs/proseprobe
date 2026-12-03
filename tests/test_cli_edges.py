import io
import json

import pytest

from proseprobe.cli import main

EVEN = (
    "The system works well. The system runs fast. The system stays calm. "
    "The system holds up. The system scales out."
)
BURSTY = (
    "Yes. The argument, which had been rehearsed for weeks in rooms that smelled "
    "of old coffee and older ambition, collapsed the moment anyone asked it a "
    "plain question about the data. Odd. Nobody minded much."
)


def _written(directory, name, text):
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def test_nothing_readable_prints_nothing_and_fails(tmp_path, capsys):
    assert main([str(tmp_path / "missing.txt")]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "missing.txt" in captured.err


def test_nothing_readable_still_prints_valid_json(tmp_path, capsys):
    assert main([str(tmp_path / "missing.txt"), "--json"]) == 1
    assert json.loads(capsys.readouterr().out) == []


def test_one_readable_file_among_failures_keeps_its_report_unlabelled(tmp_path, capsys):
    path = _written(tmp_path, "even.txt", EVEN)
    assert main([str(tmp_path / "missing.txt"), str(path)]) == 1
    captured = capsys.readouterr()
    assert "log-odds" in captured.out
    assert "even.txt:" not in captured.out


def test_a_dash_reads_standard_input(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(EVEN))
    assert main(["-", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["name"] == "-"
    assert payload["path"] == ""


def test_quotation_marks_are_printed_as_themselves(tmp_path, capsys):
    path = _written(tmp_path, "bursty.txt", BURSTY)
    assert main([str(path), "--json"]) == 0
    assert "\u201c" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("option", "message"),
    [
        (["--limit", "0"], "at least 1"),
        (["--limit", "two"], "not a whole number"),
        (["--excerpt-limit", "0"], "at least 1"),
        (["--indent=-1"], "cannot be negative"),
        (["--indent", "half"], "not a whole number"),
        (["--confidence", "high"], "is not a number"),
        (["--confidence", "0"], "between 0 and 1"),
        (["--confidence", "1"], "between 0 and 1"),
    ],
)
def test_an_option_outside_its_range_is_refused(tmp_path, capsys, option, message):
    path = _written(tmp_path, "even.txt", EVEN)
    with pytest.raises(SystemExit) as refused:
        main([str(path), *option])
    assert refused.value.code == 2
    assert message in capsys.readouterr().err
