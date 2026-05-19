"""Naïve Bayes sliding-window slide detector."""
import numpy as np
import pandas as pd
from typing import List

from .loader import Presentation


class BayesDetector:
    def __init__(
        self,
        presentation: Presentation,
        window_size: int = 5,
        laplace_alpha: float = 1.0,
    ):
        self.presentation = presentation
        self.window_size = window_size
        self.laplace_alpha = laplace_alpha
        self._build_model()

    def _build_model(self) -> None:
        slides = self.presentation.slides
        all_words = [w for slide in slides for w in slide.words]
        self.vocab = sorted(set(all_words))
        self.vocab_size = len(self.vocab)
        self.word_to_idx = {w: i for i, w in enumerate(self.vocab)}

        alpha = self.laplace_alpha
        slide_counts = []
        slide_totals = []
        for slide in slides:
            counts = np.zeros(self.vocab_size, dtype=np.float64)
            for word in slide.words:
                if word in self.word_to_idx:
                    counts[self.word_to_idx[word]] += 1
            slide_counts.append(counts)
            slide_totals.append(counts.sum())

        # Prior: proportion of corpus each slide occupies
        total_words = sum(slide_totals) or 1
        self.log_priors = np.array(
            [np.log(max(t, 1) / total_words) for t in slide_totals]
        )

        # Log-likelihood matrix (n_slides × vocab_size) with Laplace smoothing
        self.log_likelihoods = np.array(
            [
                np.log((counts + alpha) / (total + alpha * self.vocab_size))
                for counts, total in zip(slide_counts, slide_totals)
            ]
        )

    def predict(self, words: List[str]) -> np.ndarray:
        """Return normalized probability distribution over slides."""
        log_post = self.log_priors.copy()
        for word in words:
            if word in self.word_to_idx:
                log_post += self.log_likelihoods[:, self.word_to_idx[word]]
        # Numerically stable softmax
        log_post -= log_post.max()
        probs = np.exp(log_post)
        probs /= probs.sum()
        return probs

    def run_sliding_window(self) -> pd.DataFrame:
        slides = self.presentation.slides
        n = self.window_size

        # Build flat corpus and ground-truth slide map
        corpus: List[str] = []
        word_slide_map: List[int] = []
        for slide in slides:
            for word in slide.words:
                corpus.append(word)
                word_slide_map.append(slide.index)

        if len(corpus) < n:
            raise ValueError(
                f"Corpus has only {len(corpus)} words, need at least {n} for "
                f"window_size={n}."
            )

        slide_col_names = [f"slide_{s.index}_prob" for s in slides]
        slide_short_texts = [s.text[:60].replace("\n", " ") for s in slides]

        rows = []
        for i in range(len(corpus) - n + 1):
            window = corpus[i : i + n]
            true_idx = word_slide_map[i]
            probs = self.predict(window)
            pred_idx = int(np.argmax(probs))

            row: dict = {
                "position": i,
                "ngram": " ".join(window),
                "true_slide_idx": true_idx,
                "true_slide_text": slide_short_texts[true_idx],
                "predicted_slide_idx": pred_idx,
                "predicted_slide_text": slide_short_texts[pred_idx],
                "correct": true_idx == pred_idx,
            }
            for col, prob in zip(slide_col_names, probs):
                row[col] = round(float(prob), 6)

            rows.append(row)

        return pd.DataFrame(rows)
