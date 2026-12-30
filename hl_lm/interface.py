"""Minimal causal byte-level language model contract for HL-LM."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path


class BaseHLLM(ABC):
    """Causal byte-level language model interface.

    Models may use any internal representation (bytes, characters, words, BPE,
    grammars, trees, kernels, closed-form linear/ridge models, retrieval,
    program search, etc.) as long as they expose a valid next-byte probability
    distribution at inference time and obey RULES.md (no neural networks,
    no backprop, no pretrained weights, fully offline).
    """

    @abstractmethod
    def train(self, stories: Sequence[bytes]) -> None:
        """Fit the model using ONLY the provided training stories (UTF-8 bytes)."""

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist trained model state to `path` (a single file or directory)."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> "BaseHLLM":
        """Reload a trained model cleanly from `path`."""

    @abstractmethod
    def reset(self) -> None:
        """Reset all per-story context/cache state before starting a new story.

        Must NOT leak state across stories; evaluating [A, B] must give the
        exact same bits as evaluating [B, A].
        """

    @abstractmethod
    def predict(self) -> Sequence[float]:
        """Return a probability distribution of length 256 over the next byte (0..255).

        Requirements verified by eval.py:
        - len(probs) == 256
        - all p >= 0.0 and finite
        - abs(sum(probs) - 1.0) <= 1e-4
        """

    @abstractmethod
    def update(self, byte: int) -> None:
        """Advance the per-story causal state by observing one ground-truth byte (0..255).

        Within-story dynamic adaptation / caching is allowed and encouraged,
        as long as `reset()` cleanly restores the post-training state.
        """
