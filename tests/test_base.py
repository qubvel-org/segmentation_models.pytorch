import torch
import tempfile
import segmentation_models_pytorch as smp

import pytest


def test_from_pretrained_with_mismatched_keys():
    original_model = smp.Unet(classes=1)

    with tempfile.TemporaryDirectory() as temp_dir:
        original_model.save_pretrained(temp_dir)

        # we should catch warning here and check if there specific keys there
        with pytest.warns(UserWarning):
            restored_model = smp.from_pretrained(temp_dir, classes=2, strict=False)

    assert restored_model.segmentation_head[0].out_channels == 2

    # verify all the weight are the same expect mismatched ones
    original_state_dict = original_model.state_dict()
    restored_state_dict = restored_model.state_dict()

    expected_mismatched_keys = [
        "segmentation_head.0.weight",
        "segmentation_head.0.bias",
    ]
    mismatched_keys = []
    for key in original_state_dict:
        if key not in expected_mismatched_keys:
            assert torch.allclose(original_state_dict[key], restored_state_dict[key])
        else:
            mismatched_keys.append(key)

    assert len(mismatched_keys) == 2
    assert sorted(mismatched_keys) == sorted(expected_mismatched_keys)


def test_load_state_dict_keeps_mismatched_weights_for_reuse():
    source = smp.Unet(encoder_name="resnet18", encoder_weights=None, classes=1)
    target = smp.Unet(encoder_name="resnet18", encoder_weights=None, classes=2)
    weights = source.state_dict()

    with pytest.warns(UserWarning, match="Mismatched keys"):
        result = target.load_state_dict(weights, strict=False)

    assert set(result.missing_keys) == {
        "segmentation_head.0.weight",
        "segmentation_head.0.bias",
    }
    source.load_state_dict(weights, strict=True)


def test_load_state_dict_keeps_legacy_encoder_keys():
    model = smp.Unet(encoder_name="tu-mobilenetv3_small_100", encoder_weights=None)
    weights = {
        key.replace("encoder.model.", "encoder."): value
        for key, value in model.state_dict().items()
    }
    original_keys = list(weights)

    model.load_state_dict(weights)

    assert list(weights) == original_keys


def test_load_state_dict_keeps_legacy_decoder_keys():
    model = smp.DeepLabV3(encoder_name="resnet18", encoder_weights=None)
    weights = {
        key.replace("decoder.aspp.", "decoder.0."): value
        for key, value in model.state_dict().items()
    }
    original_keys = list(weights)

    model.load_state_dict(weights)

    assert list(weights) == original_keys


def test_load_state_dict_assign_keeps_checkpoint_metadata():
    import inspect

    if "assign" not in inspect.signature(torch.nn.Module.load_state_dict).parameters:
        pytest.skip("This version of torch does not support assign")

    model = smp.Unet(encoder_name="resnet18", encoder_weights=None)
    weights = model.state_dict()
    metadata = {name: values.copy() for name, values in weights._metadata.items()}

    model.load_state_dict(weights, assign=True)

    assert weights._metadata == metadata
