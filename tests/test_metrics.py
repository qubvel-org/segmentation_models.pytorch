import pytest
import torch

from segmentation_models_pytorch.metrics import get_stats


@pytest.mark.parametrize("mode", ["binary", "multilabel", "multiclass"])
def test_get_stats_transposed_masks(mode):
    output = torch.tensor([[[0, 1, 1], [1, 0, 0]]])
    target = torch.tensor([[[1, 1, 0], [1, 0, 0]]])
    kwargs = {}
    if mode == "multiclass":
        target[0, 0, 1] = 255
        kwargs = {"num_classes": 2, "ignore_index": 255}
    else:
        output = output.unsqueeze(1)
        target = target.unsqueeze(1)
        if mode == "multilabel":
            output = torch.cat([output, 1 - output], dim=1)
            target = torch.cat([target, 1 - target], dim=1)

    expected = get_stats(output, target, mode=mode, **kwargs)
    actual = get_stats(
        output.transpose(-2, -1), target.transpose(-2, -1), mode=mode, **kwargs
    )
    torch.testing.assert_close(actual, expected)
