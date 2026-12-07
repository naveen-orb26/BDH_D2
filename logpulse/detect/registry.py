"""Detector registry: the only detectors an agent may choose from."""
from logpulse.detect import d1_new_event, d2_count_distance, d3_spike, d5_iforest, supervised

DETECTORS = {m.NAME: m for m in [d1_new_event, d2_count_distance, d3_spike, d5_iforest, supervised]}
UNSUPERVISED = [n for n, m in DETECTORS.items() if not m.NEEDS_LABELS]


def available(labelled: bool) -> list[str]:
    return [n for n, m in DETECTORS.items() if labelled or not m.NEEDS_LABELS]


def describe() -> dict:
    return {n: m.DESCRIPTION for n, m in DETECTORS.items()}
