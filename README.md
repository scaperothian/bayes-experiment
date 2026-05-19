# bayes-experiment

Bayesian sliding-window slide detection for ProPresenter presentations.

Given a ProPresenter presentation JSON, this tool concatenates all slide text into a
corpus, strides an N-word window across the entire corpus one word at a time, and at
each step applies Naïve Bayes to estimate the probability that the current window
belongs to each slide.  Results are saved to CSV and visualized in a Jupyter notebook.

## Quick start

```bash
# Install dependencies
poetry install

# Run detector on a presentation (default window size = 5)
poetry run python -m bayes_detector.main \
    ../propresenter-train/output/"Your Way Is Better.json" \
    --window-size 5 \
    --output output/your_way_is_better.csv

# Launch notebook
poetry run jupyter notebook notebooks/results.ipynb
```

## Project layout

```
bayes-experiment/
├── src/
│   └── bayes_detector/
│       ├── loader.py   # Parse presentation JSON into Slide objects
│       ├── model.py    # Naïve-Bayes model and sliding-window runner
│       └── main.py     # CLI entry point
├── tests/              # pytest test suite
├── notebooks/
│   └── results.ipynb   # Interactive CSV explorer
├── output/             # Generated CSVs (git-ignored)
├── venv/               # Project virtual environment
├── pyproject.toml
├── CLAUDE.md
└── README.md
```

## Running tests

```bash
poetry run pytest
```
