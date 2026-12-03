import pytest

from proseprobe import FEATURES, extract_features

SINGLE = "The dog slept on the warm floor by the door."
BULLETS = "Setup checklist\n\n- alpha one\n- beta two\n- gamma three\n"
DASHED = "The plan \u2014 a good one \u2014 shipped on time. Nobody objected to it."
HYPHENATED = "A hand-drawn sign hung on the half-open gate by the road."
COMMAS = "First, we went. Second, we stopped. Third, we left. Fourth, we slept."
PRONOUNS = "I went home. We stayed in. My dog barked at them. They left early."
TINY = "The dog sat. It slept."
NUMERIC = "42, 17; 3!"
UNCLOSED = "Intro line here.\n\n```\nalpha beta\n"


def test_a_text_without_word_tokens_rates_everything_at_zero():
    features = extract_features(NUMERIC)
    assert features.value("word_count") == 0.0
    assert features.value("mean_sentence_length") == 0.0
    assert features.value("sentence_length_cv") == 0.0
    assert features.value("burstiness") == 0.0
    assert features.value("comma_rate") == 0.0
    assert features.value("semicolon_rate") == 0.0
    assert features.value("function_word_ratio") == 0.0
    assert features.value("first_person_ratio") == 0.0
    assert features.value("discourse_marker_rate") == 0.0
    assert features["function_word_ratio"].detail == {}


def test_whitespace_alone_measures_as_an_empty_text():
    features = extract_features("   \n\n \t \n")
    assert features.value("word_count") == 0.0
    assert features.value("comma_rate") == 0.0
    assert features.value("punctuation_diversity") == 0.0
    assert features.value("protected_word_count") == 0.0


def test_a_single_sentence_has_no_spread_and_quotes_itself_once():
    features = extract_features(SINGLE)
    assert features.value("sentence_count") == 1.0
    assert features.value("sentence_length_stdev") == 0.0
    assert features.value("sentence_length_range") == 0.0
    assert features.value("burstiness") == -1.0
    evidence = features["mean_sentence_length"].evidence
    assert len(evidence) == 1
    assert evidence[0].startswith("The dog slept")
    assert features["sentence_length_stdev"].evidence == evidence


def test_list_markers_and_hyphens_do_not_count_as_dashes():
    assert extract_features(BULLETS).value("dash_rate") == 0.0
    assert extract_features(HYPHENATED).value("dash_rate") == 0.0
    dashed = extract_features(DASHED)
    assert dashed.value("dash_rate") > 0.0
    assert dashed["dash_rate"].evidence


def test_a_list_of_one_item_has_no_length_variation():
    features = extract_features("- only one item here\n")
    assert features.value("list_item_ratio") == 1.0
    assert features.value("list_item_length_cv") == 0.0
    assert len(features["list_item_ratio"].evidence) == 1


def test_evidence_is_capped_at_a_few_quotes():
    commas = extract_features(COMMAS)
    assert commas.value("comma_rate") > 0.0
    assert len(commas["comma_rate"].evidence) == 2
    assert len(extract_features(PRONOUNS)["first_person_ratio"].evidence) == 2
    items = extract_features("- one\n- two\n- three\n- four\n- five\n")
    assert len(items["list_item_ratio"].evidence) == 3


def test_a_measurement_with_no_sentence_long_enough_quotes_nothing():
    features = extract_features(TINY)
    assert features.value("function_word_ratio") > 0.0
    assert features["function_word_ratio"].evidence == ()


def test_an_unclosed_fence_hides_its_words_from_every_measurement():
    features = extract_features(UNCLOSED)
    assert features.value("word_count") == 3.0
    assert features.value("protected_word_count") == 2.0


def test_a_url_leaves_the_sentence_around_it_measured_as_prose():
    with_url = extract_features("See https://example.org/alpha/beta for details, please.")
    without_url = extract_features("See for details, please.")
    assert with_url.value("word_count") == without_url.value("word_count")
    assert with_url.value("comma_rate") == without_url.value("comma_rate")
    assert with_url.value("protected_word_count") > 0.0


def test_the_feature_set_holds_every_declared_feature_once_and_nothing_else():
    features = extract_features(SINGLE)
    assert list(features) == [spec.name for spec in FEATURES]
    assert len(features) == len(FEATURES)
    assert features.to_dict() == {name: features[name].value for name in features}
    assert all(isinstance(value, float) for value in features.to_dict().values())
    assert "no_such_feature" not in features
    with pytest.raises(KeyError):
        features["no_such_feature"]
    with pytest.raises(KeyError):
        features.value("no_such_feature")
