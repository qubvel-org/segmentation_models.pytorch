import pytest
import torch

from segmentation_models_pytorch import metrics


def test_rare_pixel_errors_survive_micro_reduction():
    # Counts from 96 masks of 1024 x 1024 pixels with three misclassified pixels.
    tp, fp, fn, tn = 2**25 - 1, 2, 1, 2**26 - 2
    stats = [torch.tensor([[count]]) for count in (tp, fp, fn, tn)]
    expected = {
        metrics.false_negative_rate: fn / (tp + fn),
        metrics.false_positive_rate: fp / (tn + fp),
        metrics.false_discovery_rate: fp / (tp + fp),
        metrics.false_omission_rate: fn / (tn + fn),
        metrics.positive_likelihood_ratio: (tp / (tp + fn)) / (fp / (tn + fp)),
        metrics.negative_likelihood_ratio: (fn / (tp + fn)) / (tn / (tn + fp)),
    }
    for metric, value in expected.items():
        actual = metric(*stats, reduction="micro")
        assert actual.item() == pytest.approx(value), metric.__name__
