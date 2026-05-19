import json
import pytest
from pathlib import Path
from bayes_detector.loader import load_presentation, tokenize, Presentation, Slide


SAMPLE_JSON = {
    "presentation": {
        "id": {"uuid": "abc", "name": "Test Presentation", "index": 0},
        "groups": [
            {
                "name": "Verse 1",
                "color": None,
                "slides": [
                    {"enabled": True, "notes": "", "text": "Hello world", "label": ""},
                    {"enabled": True, "notes": "", "text": "Foo bar baz", "label": ""},
                    {"enabled": False, "notes": "", "text": "Disabled slide", "label": ""},
                ],
            }
        ],
        "has_timeline": False,
        "presentation_path": "/fake/path.pro",
        "destination": "presentation",
    }
}


@pytest.fixture
def sample_json_path(tmp_path: Path) -> Path:
    p = tmp_path / "sample.json"
    p.write_text(json.dumps(SAMPLE_JSON))
    return p


def test_tokenize_basic():
    assert tokenize("Hello, World!") == ["hello", "world"]


def test_tokenize_strips_punctuation():
    assert tokenize("it's a test.") == ["its", "a", "test"]


def test_tokenize_empty():
    assert tokenize("") == []


def test_load_presentation_name(sample_json_path):
    pres = load_presentation(str(sample_json_path))
    assert pres.name == "Test Presentation"


def test_load_presentation_skips_disabled(sample_json_path):
    pres = load_presentation(str(sample_json_path))
    # Only 2 enabled slides
    assert len(pres.slides) == 2


def test_load_presentation_slide_words(sample_json_path):
    pres = load_presentation(str(sample_json_path))
    assert pres.slides[0].words == ["hello", "world"]
    assert pres.slides[1].words == ["foo", "bar", "baz"]


def test_load_presentation_slide_index(sample_json_path):
    pres = load_presentation(str(sample_json_path))
    assert pres.slides[0].index == 0
    assert pres.slides[1].index == 1


def test_load_presentation_group_name(sample_json_path):
    pres = load_presentation(str(sample_json_path))
    assert pres.slides[0].group_name == "Verse 1"
