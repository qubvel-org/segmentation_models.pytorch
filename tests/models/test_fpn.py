import torch

import segmentation_models_pytorch as smp
from tests.models import base


class TestFpnModel(base.BaseModelTester):
    test_model_type = "fpn"
    files_for_diff = [r"decoders/fpn/", r"base/"]

    def test_interpolation(self):
        # test bilinear
        model_1 = smp.create_model(
            self.test_model_type,
            self.test_encoder_name,
            decoder_interpolation="bilinear",
        )
        assert model_1.decoder.p2.interpolation_mode == "bilinear"
        assert model_1.decoder.p3.interpolation_mode == "bilinear"
        assert model_1.decoder.p4.interpolation_mode == "bilinear"

        # test bicubic
        model_2 = smp.create_model(
            self.test_model_type,
            self.test_encoder_name,
            decoder_interpolation="bicubic",
        )
        assert model_2.decoder.p2.interpolation_mode == "bicubic"
        assert model_2.decoder.p3.interpolation_mode == "bicubic"
        assert model_2.decoder.p4.interpolation_mode == "bicubic"

    def test_output_shape_at_encoder_depths(self):
        # default upsampling is derived from encoder_depth, so the output
        # spatial size must match the input at every depth
        sample = self._get_sample()
        for depth in [3, 4, 5]:
            model = smp.create_model(
                self.test_model_type,
                self.test_encoder_name,
                encoder_weights=None,
                encoder_depth=depth,
            ).eval()
            with torch.inference_mode():
                output = model(sample)
            assert output.shape[2:] == sample.shape[2:]

        # an explicit upsampling factor is still honoured as before:
        # at the default depth of 5 the decoder output stride is 4, so
        # upsampling=2 must give half the input size
        model = smp.create_model(
            self.test_model_type,
            self.test_encoder_name,
            encoder_weights=None,
            encoder_depth=5,
            upsampling=2,
        ).eval()
        with torch.inference_mode():
            output = model(sample)
        assert output.shape[2] == sample.shape[2] // 2
        assert output.shape[3] == sample.shape[3] // 2
