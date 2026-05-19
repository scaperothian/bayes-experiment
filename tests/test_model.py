import numpy as np
import pytest
from bayes_detector.loader import Presentation, Slide
from bayes_detector.model import BayesDetector


def make_presentation(slide_texts: list[str]) -> Presentation:
    slides = [
        Slide(
            index=i,
            group_name="",
            text=text,
            words=text.lower().split(),
        )
        for i, text in enumerate(slide_texts)
    ]
    return Presentation(name="Test", slides=slides)


@pytest.fixture
def simple_presentation():
    return make_presentation(
        [
            "mary had a little lamb",
            "everywhere that mary went",
            "her fleece was white as snow",
        ]
    )


def test_vocab_built(simple_presentation):
    det = BayesDetector(simple_presentation, window_size=2)
    assert "mary" in det.vocab
    assert "lamb" in det.vocab


def test_predict_returns_distribution(simple_presentation):
    det = BayesDetector(simple_presentation, window_size=2)
    probs = det.predict(["mary", "went"])
    assert probs.shape == (3,)
    assert abs(probs.sum() - 1.0) < 1e-6
    assert (probs >= 0).all()


def test_predict_favors_correct_slide(simple_presentation):
    det = BayesDetector(simple_presentation, window_size=3)
    # "white as snow" are exclusive to slide 2
    probs = det.predict(["white", "as", "snow"])
    assert np.argmax(probs) == 2


def test_predict_unknown_word_does_not_crash(simple_presentation):
    det = BayesDetector(simple_presentation, window_size=2)
    probs = det.predict(["zzz", "yyy"])
    assert abs(probs.sum() - 1.0) < 1e-6


def test_sliding_window_shape(simple_presentation):
    n = 3
    det = BayesDetector(simple_presentation, window_size=n)
    df = det.run_sliding_window()
    total_words = sum(len(s.words) for s in simple_presentation.slides)
    assert len(df) == total_words - n + 1


def test_sliding_window_columns(simple_presentation):
    det = BayesDetector(simple_presentation, window_size=2)
    df = det.run_sliding_window()
    assert "position" in df.columns
    assert "ngram" in df.columns
    assert "true_slide_idx" in df.columns
    assert "predicted_slide_idx" in df.columns
    assert "correct" in df.columns
    assert "slide_0_prob" in df.columns


def test_sliding_window_raises_on_short_corpus():
    pres = make_presentation(["one two"])
    det = BayesDetector(pres, window_size=5)
    with pytest.raises(ValueError, match="only 2 words"):
        det.run_sliding_window()


def test_sliding_window_accuracy_perfect_unique_words():
    # Each slide has fully unique words; window = all words of a slide
    pres = make_presentation(
        ["alpha beta gamma", "delta epsilon zeta", "eta theta iota"]
    )
    det = BayesDetector(pres, window_size=3)
    df = det.run_sliding_window()
    # Windows that start on slide boundaries should be classified correctly
    first_window = df[df["position"] == 0].iloc[0]
    assert first_window["predicted_slide_idx"] == 0
