import unittest
import warnings

import torch

import segmentation_models_pytorch as smp
from tests.encoders import base
from tests.utils import (
    default_device,
    has_timm_test_models,
    requires_timm_greater_or_equal,
)

# check if timm >= 1.0.12
timm_encoders = [
    "tu-resnet18",  # for timm universal traditional-like encoder
    "tu-convnext_atto",  # for timm universal transformer-like encoder
    "tu-darknet17",  # for timm universal vgg-like encoder
]

if has_timm_test_models:
    timm_encoders.insert(0, "tu-test_resnet.r160_in1k")


class TestTimmUniversalEncoder(base.BaseEncoderTester):
    encoder_names = timm_encoders
    files_for_diff = ["encoders/timm_universal.py"]


@requires_timm_greater_or_equal("1.0.0")
class TestTimmUniversalViTEncoder(base.BaseEncoderTester):
    """Test timm universal encoder support for ViT-style single-resolution encoders."""

    encoder_names = ["tu-vit_tiny_patch16_224"]
    default_height = 224
    default_width = 224
    files_for_diff = ["encoders/timm_universal.py"]


@requires_timm_greater_or_equal("1.0.16")
class TestTimmUniversalBEiTEncoder(base.BaseEncoderTester):
    """Test BEiT-family encoders, BEiT-3 was added to timm in v1.0.16."""

    encoder_names = ["tu-beit3_base_patch16_224"]
    default_height = 224
    default_width = 224
    files_for_diff = ["encoders/timm_universal.py"]

    def get_tiny_encoder(self):
        # Use a smaller ViT-style encoder for compile/export/script checks
        return smp.encoders.get_encoder("tu-vit_tiny_patch16_224", encoder_weights=None)

    def test_beit_family_encoders(self):
        sample = self._get_sample().to(default_device)
        encoder_names = [
            "tu-beit3_base_patch16_224",
            "tu-beit_base_patch16_224",
            "tu-beitv2_base_patch16_224",
        ]
        for encoder_name in encoder_names:
            with self.subTest(encoder_name=encoder_name):
                encoder = (
                    smp.encoders.get_encoder(encoder_name, encoder_weights=None)
                    .to(default_device)
                    .eval()
                )
                with torch.inference_mode():
                    features = encoder(sample)

                strides = [sample.shape[-2] // f.shape[-2] for f in features]
                self.assertEqual(strides, [1, 2, 4, 8, 16, 32])
                self.assertEqual(encoder.out_channels, [3, 0, 768, 768, 768, 768])

    def test_beit_with_decoders(self):
        sample = self._get_sample().to(default_device)
        for arch in [
            "unet",
            "fpn",
            "pan",
            "deeplabv3plus",
            "upernet",
            "segformer",
        ]:
            with self.subTest(arch=arch):
                model = (
                    smp.create_model(
                        arch,
                        encoder_name="tu-beit3_base_patch16_224",
                        encoder_weights=None,
                        classes=2,
                    )
                    .to(default_device)
                    .eval()
                )
                with torch.inference_mode():
                    output = model(sample)
                self.assertEqual(output.shape, (1, 2, 224, 224))

    def test_beit3_with_dpt(self):
        model = (
            smp.DPT(
                encoder_name="tu-beit3_base_patch16_224",
                encoder_weights=None,
                encoder_depth=4,
                decoder_intermediate_channels=(16, 32, 64, 64),
                decoder_fusion_channels=16,
                classes=2,
            )
            .to(default_device)
            .eval()
        )
        sample = self._get_sample().to(default_device)
        with torch.inference_mode():
            output = model(sample)
        self.assertEqual(output.shape, (1, 2, 224, 224))


class TestTimmUniversalEncoderWeightsWarning(unittest.TestCase):
    """Test that tu- encoders emit appropriate warnings for encoder_weights."""

    def test_string_weights_emits_warning(self):
        with self.assertWarns(UserWarning):
            smp.encoders.get_encoder("tu-resnet18", weights="imagenet")

    def test_true_weights_no_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            smp.encoders.get_encoder("tu-resnet18", weights=True)

    def test_none_weights_no_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            smp.encoders.get_encoder("tu-resnet18", weights=None)
