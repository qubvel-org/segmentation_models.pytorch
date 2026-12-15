import torch

import segmentation_models_pytorch as smp
from tests.models import base


class TestPspModel(base.BaseModelTester):
    test_model_type = "pspnet"
    files_for_diff = [r"decoders/pspnet/", r"base/"]

    default_batch_size = 2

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
        # at the default depth of 3 the decoder output stride is 8, so
        # upsampling=4 must give half the input size
        model = smp.create_model(
            self.test_model_type,
            self.test_encoder_name,
            encoder_weights=None,
            encoder_depth=3,
            upsampling=4,
        ).eval()
        with torch.inference_mode():
            output = model(sample)
        assert output.shape[2] == sample.shape[2] // 2
        assert output.shape[3] == sample.shape[3] // 2
