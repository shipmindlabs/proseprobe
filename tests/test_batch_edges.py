import json

from proseprobe import (
    SUMMARY_FILENAME,
    extract_features,
    score_directory,
    score_documents,
    score_paths,
    split_words,
    write_reports,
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
CODE_ONLY = "`alpha beta gamma`"


def test_names_that_slug_onto_each_other_get_numbered_report_files():
    batch = score_documents(
        [("a/b.txt", EVEN), ("a-b.txt", EVEN), ("a\\b.txt", EVEN)]
    )
    assert batch.filenames() == (
        "a-b.txt.json",
        "a-b.txt-2.json",
        "a-b.txt-3.json",
    )


def test_a_name_with_nothing_safe_in_it_still_gets_a_file():
    batch = score_documents([("", EVEN), ("...", EVEN)])
    assert batch.filenames() == ("document.json", "document-2.json")


def test_colliding_names_still_write_one_readable_report_each(tmp_path):
    batch = score_documents([("a/b.txt", EVEN), ("a-b.txt", BURSTY)])
    target = tmp_path / "out"
    write_reports(batch, target)

    summary = json.loads((target / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert [entry["file"] for entry in summary["reports"]] == [
        "a-b.txt.json",
        "a-b.txt-2.json",
    ]
    assert {entry["name"] for entry in summary["reports"]} == {"a/b.txt", "a-b.txt"}
    for entry in summary["reports"]:
        payload = json.loads((target / entry["file"]).read_text(encoding="utf-8"))
        assert payload["name"] == entry["name"]


def test_the_same_name_twice_keeps_two_documents(tmp_path):
    batch = score_documents([("a.txt", EVEN), ("a.txt", BURSTY)])
    assert [document.name for document in batch.documents] == ["a.txt", "a.txt"]
    assert batch.filenames() == ("a.txt.json", "a.txt-2.json")

    written = write_reports(batch, tmp_path / "out")
    assert len(written) == 3
    assert len({path.name for path in written}) == 3


def test_a_missing_file_is_recorded_as_unread_with_its_reason(tmp_path):
    present = tmp_path / "here.txt"
    present.write_text(EVEN, encoding="utf-8")

    batch = score_paths([tmp_path / "gone.txt", present])
    assert [document.name for document in batch.documents] == ["here.txt"]
    assert [record.name for record in batch.unread] == ["gone.txt"]
    assert "gone.txt" in batch.unread[0].reason
    assert batch.unread[0].to_dict()["path"] == str(tmp_path / "gone.txt")
    assert "1 file could not be read" in batch.headline()
    assert any("gone.txt" in note for note in batch.notes())


def test_paths_keep_the_order_they_were_given(tmp_path):
    first = tmp_path / "one.txt"
    second = tmp_path / "two.md"
    first.write_text(EVEN, encoding="utf-8")
    second.write_text(BURSTY, encoding="utf-8")

    batch = score_paths([second, first])
    assert [document.name for document in batch.documents] == ["two.md", "one.txt"]


def test_a_directory_matching_a_pattern_is_not_a_document(tmp_path):
    (tmp_path / "chapter.txt").mkdir()
    (tmp_path / "real.txt").write_text(EVEN, encoding="utf-8")

    batch = score_directory(tmp_path)
    assert [document.name for document in batch.documents] == ["real.txt"]
    assert batch.unread == ()


def test_patterns_that_overlap_do_not_score_a_file_twice(tmp_path):
    (tmp_path / "real.txt").write_text(EVEN, encoding="utf-8")

    batch = score_directory(tmp_path, patterns=("*.txt", "*.txt", "*.t*"))
    assert [document.name for document in batch.documents] == ["real.txt"]


def test_an_empty_directory_scores_nothing_and_says_so(tmp_path):
    batch = score_directory(tmp_path)
    assert batch.documents == ()
    assert batch.unread == ()
    assert "No document was scored." in batch.headline()

    summary = batch.summary()
    assert summary["features_moved"] == []
    assert set(summary["bands"].values()) == {0}
    assert summary["words"] == 0


def test_a_document_the_scale_cannot_measure_still_gets_a_report():
    batch = score_documents([("empty.txt", "")])
    document = batch.documents[0]
    assert document.words == 0
    assert document.score.value == 0.5
    assert document.score.contributions == ()

    summary = batch.summary()
    assert summary["documents"] == 1
    assert summary["scale"]["mean"] == 0.5
    assert summary["scale"]["mean_interval_width"] == 1.0
    assert summary["bands"]["middle"] == 1
    assert summary["features_moved"] == []
    assert sum(summary["cautions"].values()) == 1
    assert summary["reports"][0]["interval"] == [0.0, 1.0]
    assert any("wider than half" in note for note in summary["notes"])


def test_words_count_the_tokens_in_the_file_and_the_score_says_what_it_left_out():
    document = score_documents([("code.md", CODE_ONLY)]).documents[0]
    assert document.words == len(split_words(CODE_ONLY)) == 3
    assert extract_features(CODE_ONLY).value("word_count") == 0.0
    assert any("3 words inside code" in note for note in document.score.notes)


def test_the_summary_points_at_each_report_with_rounded_numbers():
    batch = score_documents([("even.txt", EVEN)])
    result = batch.documents[0].score
    entry = batch.summary()["reports"][0]
    assert entry["value"] == round(result.value, 6)
    assert entry["interval"] == [round(result.low, 6), round(result.high, 6)]
    assert entry["band"] == result.band.name
    assert entry["caution"] == result.guard.caution.name


def test_a_single_document_puts_the_whole_scale_on_one_value():
    scale = score_documents([("even.txt", EVEN)]).summary()["scale"]
    assert scale["mean"] == scale["median"] == scale["lowest"] == scale["highest"]
    assert "1 document scored" in score_documents([("even.txt", EVEN)]).headline()


def test_writing_the_same_batch_twice_overwrites_its_reports(tmp_path):
    target = tmp_path / "deep" / "reports"
    batch = score_documents([("even.txt", EVEN)])
    first = write_reports(batch, target)
    second = write_reports(batch, target)
    assert first == second
    assert sorted(path.name for path in target.iterdir()) == [
        "even.txt.json",
        SUMMARY_FILENAME,
    ]
    assert (target / "even.txt.json").read_text(encoding="utf-8").endswith("\n")


def test_the_requested_confidence_reaches_every_document_measured_or_not():
    batch = score_documents([("empty.txt", ""), ("even.txt", EVEN)], confidence=0.99)
    assert [document.score.confidence for document in batch.documents] == [0.99, 0.99]
    assert "99% confidence" in batch.headline()
