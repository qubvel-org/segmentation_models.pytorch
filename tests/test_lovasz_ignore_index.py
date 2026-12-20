import pytest
import torch

from segmentation_models_pytorch.losses import LovaszLoss


@pytest.mark.parametrize("per_image", [False, True])
def test_lovasz_multiclass_all_pixels_ignored(per_image):
    logits = torch.zeros(2, 3, 2, 2, requires_grad=True)
    labels = torch.full((2, 2, 2), 255, dtype=torch.long)
    criterion = LovaszLoss("multiclass", per_image=per_image, ignore_index=255)

    loss = criterion(logits, labels)
    torch.testing.assert_close(loss, logits.new_zeros(()))
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize("per_image", [False, True])
@pytest.mark.parametrize("ignored_image", [0, 1])
def test_lovasz_multiclass_one_image_ignored(per_image, ignored_image):
    logits = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2) / 8
    logits.requires_grad_()
    labels = torch.tensor([[[0, 1], [2, 255]], [[2, 1], [0, 255]]])
    labels[ignored_image].fill_(255)
    criterion = LovaszLoss("multiclass", per_image=per_image, ignore_index=255)

    valid_image = 1 - ignored_image
    valid_logits = logits.detach()[[valid_image]].requires_grad_()
    reference = criterion(valid_logits, labels[[valid_image]])
    if per_image:
        reference = reference / 2

    loss = criterion(logits, labels)
    torch.testing.assert_close(loss, reference)
    loss.backward()
    reference.backward()
    torch.testing.assert_close(logits.grad[valid_image], valid_logits.grad[0])
    torch.testing.assert_close(
        logits.grad[ignored_image], torch.zeros_like(logits[ignored_image])
    )
