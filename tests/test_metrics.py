import torch

from segmentation_models_pytorch.metrics import get_stats


def test_multiclass_stats_batched_ignore_index():
    output = torch.tensor([[[0, 1], [2, 1]], [[2, 0], [1, 1]]])
    target = torch.tensor([[[0, 2], [2, -1]], [[-1, -1], [-1, -1]]])
    expected = (
        [[1, 0, 1], [0, 0, 0]],
        [[0, 1, 0], [0, 0, 0]],
        [[0, 0, 1], [0, 0, 0]],
        [[2, 2, 1], [0, 0, 0]],
    )

    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        stats = get_stats(
            output.to(device),
            target.to(device),
            mode="multiclass",
            num_classes=3,
            ignore_index=-1,
        )
        for actual, counts in zip(stats, expected):
            torch.testing.assert_close(actual, torch.tensor(counts))
