"""Offline aspect normalization and embedding-cluster checks."""

import numpy as np
import pandas as pd

from cfip.features.aspect_normalize import normalize_frame, normalize_term


class StubEmbedder:
    """Deterministic vectors with two intentionally close observed forms."""

    def encode(self, sentences):
        vectors = {"battery": [1.0, 0.0], "power cell": [0.99, 0.01], "screen": [0.0, 1.0]}
        return np.asarray([vectors[item] for item in sentences])


def test_normalize_terms_and_cluster_without_model_download():
    assert normalize_term("The Battery") == "battery"
    frame = pd.DataFrame(
        {
            "review_id": ["1", "2", "3"],
            "category": ["Electronics"] * 3,
            "term": ["The battery", "power cell", "screen"],
            "polarity": ["pos", "pos", "neg"],
            "confidence": [0.9, 0.8, 0.7],
        }
    )
    normalized, clusters = normalize_frame(frame, embedder=StubEmbedder(), distance_threshold=0.1)
    assert normalized["canonical_aspect"].tolist() == ["battery", "battery", "screen"]
    assert clusters.set_index("canonical_aspect").loc["battery", "counts"] == 2
