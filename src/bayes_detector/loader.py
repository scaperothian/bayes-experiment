"""Load and parse ProPresenter JSON presentation files into Slide objects."""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class Slide:
    index: int
    group_name: str
    text: str
    words: List[str] = field(default_factory=list)


@dataclass
class Presentation:
    name: str
    slides: List[Slide]


def tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return [w for w in text.split() if w]


def load_presentation(path: str) -> Presentation:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    pres = data["presentation"]
    name = pres["id"]["name"]
    slides: List[Slide] = []
    slide_idx = 0

    for group in pres["groups"]:
        group_name = group.get("name", "")
        for slide_data in group["slides"]:
            if not slide_data.get("enabled", True):
                continue
            text = slide_data.get("text", "")
            slides.append(
                Slide(
                    index=slide_idx,
                    group_name=group_name,
                    text=text,
                    words=tokenize(text),
                )
            )
            slide_idx += 1

    return Presentation(name=name, slides=slides)
