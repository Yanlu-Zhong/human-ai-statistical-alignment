import pandas as pd

from hai_mwe_alignment.metrics import compute_alignment_metrics


def test_compute_alignment_metrics_minimal():
    data = pd.DataFrame({
        "proficiency_label": ["Human", "Human", "Human"],
        "frequency_coca_z": [-1, 0, 1],
        "dispersion_coca_z": [-1, 0, 1],
        "forward_coca_z": [-1, 0, 1],
        "backward_coca_z": [-1, 0, 1],
        "frequency_z": [-1, 0, 1],
        "dispersion_z": [-1, 0, 1],
        "forward_z": [-1, 0, 1],
        "backward_z": [-1, 0, 1],
        "frequency_quartile": [1, 2, 4],
        "frequency_corpus_quartile": [1, 2, 4],
        "dispersion_quartile": [1, 2, 4],
        "dispersion_corpus_quartile": [1, 2, 4],
        "forward_quartile": [1, 2, 4],
        "forward_corpus_quartile": [1, 2, 4],
        "backward_quartile": [1, 2, 4],
        "backward_corpus_quartile": [1, 2, 4],
        "frequency_abs_error": [0, 0, 0],
        "dispersion_abs_error": [0, 0, 0],
        "forward_abs_error": [0, 0, 0],
        "backward_abs_error": [0, 0, 0],
    })
    out = compute_alignment_metrics(data)
    assert set(out["metric"]) == {"frequency", "dispersion", "forward", "backward"}
    assert out["pearson_r"].min() > 0.99
