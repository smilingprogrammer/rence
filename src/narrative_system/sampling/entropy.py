"""Entropy-aware sampling utilities."""
from __future__ import annotations

from collections import deque
from typing import Deque, Iterable, List
import math

from narrative_system.config import get_settings


class EntropyController:
    def __init__(self, window: int = 50) -> None:
        settings = get_settings()
        self.window: Deque[float] = deque(maxlen=window)
        self.min_entropy = settings.min_entropy
        self.max_entropy = settings.max_entropy
        self.base_temperature = settings.base_temperature
        self.max_temperature = settings.max_temperature

    @staticmethod
    def _entropy(probabilities: Iterable[float]) -> float:
        entropy = 0.0
        for p in probabilities:
            if p <= 0:
                continue
            entropy -= p * math.log(p)
        return entropy

    def record(self, probabilities: Iterable[float]) -> float:
        value = self._entropy(probabilities)
        self.window.append(value)
        return value

    def current_entropy(self) -> float:
        if not self.window:
            return (self.min_entropy + self.max_entropy) / 2
        return sum(self.window) / len(self.window)

    def schedule_parameters(self) -> dict:
        entropy = self.current_entropy()
        if entropy < self.min_entropy:
            temperature = max(0.2, self.base_temperature - 0.2)
            top_p = 0.8
        elif entropy > self.max_entropy:
            temperature = min(self.max_temperature, self.base_temperature + 0.2)
            top_p = 0.95
        else:
            temperature = self.base_temperature
            top_p = 0.9
        repetition_penalty = 1.1 if entropy < self.min_entropy else 1.0
        return {
            "temperature": round(temperature, 2),
            "top_p": round(top_p, 2),
            "repetition_penalty": repetition_penalty,
            "entropy": entropy,
        }

    def adjust_parameters(self, previous: dict | None = None) -> dict:
        params = self.schedule_parameters()
        if previous:
            params = {**previous, **params}
        return params
