"""CLI entry point: run Bayesian sliding-window detection and write CSV."""
import argparse
from pathlib import Path

from .loader import load_presentation
from .model import BayesDetector


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bayesian sliding-window slide detector for ProPresenter JSON files."
    )
    parser.add_argument("presentation_json", help="Path to ProPresenter JSON file")
    parser.add_argument(
        "--window-size", type=int, default=5, help="N-gram window size (default: 5)"
    )
    parser.add_argument(
        "--output",
        default="output/results.csv",
        help="Output CSV path (default: output/results.csv)",
    )
    args = parser.parse_args()

    print(f"Loading: {args.presentation_json}")
    presentation = load_presentation(args.presentation_json)
    total_words = sum(len(s.words) for s in presentation.slides)
    print(
        f"  Presentation: {presentation.name!r} | "
        f"{len(presentation.slides)} slides | {total_words} words"
    )

    print(f"Building model (window_size={args.window_size})...")
    detector = BayesDetector(presentation, window_size=args.window_size)
    print(f"  Vocabulary size: {detector.vocab_size}")

    print("Running sliding window...")
    df = detector.run_sliding_window()

    accuracy = df["correct"].mean()
    n_windows = len(df)
    print(f"  Windows: {n_windows} | Accuracy: {accuracy:.1%}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"  Saved → {out_path}")


if __name__ == "__main__":
    main()
