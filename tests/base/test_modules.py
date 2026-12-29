import pytest
import torch
from torch import nn
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.base.modules import Conv2dReLU


def test_conv2drelu_batchnorm():
    module = Conv2dReLU(3, 16, kernel_size=3, padding=1, use_norm="batchnorm")

    assert isinstance(module[0], nn.Conv2d)
    assert isinstance(module[1], nn.BatchNorm2d)
    assert isinstance(module[2], nn.ReLU)


def test_conv2drelu_batchnorm_with_keywords():
    module = Conv2dReLU(
        3,
        16,
        kernel_size=3,
        padding=1,
        use_norm={"type": "batchnorm", "momentum": 1e-4, "affine": False},
    )

    assert isinstance(module[0], nn.Conv2d)
    assert isinstance(module[1], nn.BatchNorm2d)
    assert module[1].momentum == 1e-4 and module[1].affine is False
    assert isinstance(module[2], nn.ReLU)


def test_conv2drelu_identity():
    module = Conv2dReLU(3, 16, kernel_size=3, padding=1, use_norm="identity")

    assert isinstance(module[0], nn.Conv2d)
    assert isinstance(module[1], nn.Identity)
    assert isinstance(module[2], nn.ReLU)


def test_conv2drelu_layernorm():
    module = Conv2dReLU(3, 16, kernel_size=3, padding=1, use_norm="layernorm")

    assert isinstance(module[0], nn.Conv2d)
    assert isinstance(module[1], nn.LayerNorm)
    assert isinstance(module[2], nn.ReLU)


def test_conv2drelu_instancenorm():
    module = Conv2dReLU(3, 16, kernel_size=3, padding=1, use_norm="instancenorm")

    assert isinstance(module[0], nn.Conv2d)
    assert isinstance(module[1], nn.InstanceNorm2d)
    assert isinstance(module[2], nn.ReLU)


def test_conv2drelu_inplace():
    try:
        from inplace_abn import InPlaceABN
    except ImportError:
        pytest.skip("InPlaceABN is not installed")

    module = Conv2dReLU(3, 16, kernel_size=3, padding=1, use_norm="inplace")

    assert len(module) == 3
    assert isinstance(module[0], nn.Conv2d)
    assert isinstance(module[1], InPlaceABN)
    assert isinstance(module[2], nn.Identity)


def test_conv2drelu_layernorm_normalizes_channels():
    # a large eps, and a different weight and bias per channel, so that ignoring one of them fails
    use_norm = {"type": "layernorm", "eps": 0.1}
    module = Conv2dReLU(3, 16, kernel_size=3, padding=1, use_norm=use_norm)
    norm = module[1]
    nn.init.uniform_(norm.weight, 0.5, 2.0)
    nn.init.uniform_(norm.bias, 0.5, 2.0)
    x = torch.randn(2, 3, 8, 10)

    # hand calculation: normalize each pixel over the channel dimension
    features = module[0](x)
    mean = features.mean(dim=1, keepdim=True)
    var = features.var(dim=1, keepdim=True, unbiased=False)
    expected = (features - mean) / torch.sqrt(var + 0.1)
    expected = expected * norm.weight.view(1, -1, 1, 1) + norm.bias.view(1, -1, 1, 1)

    torch.testing.assert_close(module(x), torch.relu(expected))


@pytest.mark.parametrize(
    "model_name", ["unet", "unetplusplus", "linknet", "manet", "pspnet"]
)
@pytest.mark.parametrize(
    "use_norm", ["layernorm", "instancenorm", {"type": "batchnorm", "affine": False}]
)
def test_decoder_use_norm_forward(model_name, use_norm):
    model = smp.create_model(
        model_name, "resnet18", encoder_weights=None, decoder_use_norm=use_norm
    )
    x = torch.randn(2, 3, 64, 64)
    assert model(x).shape == (2, 1, 64, 64)


def test_upernet_decoder_layernorm_forward():
    model = smp.UPerNet("resnet18", encoder_weights=None, decoder_use_norm="layernorm")
    x = torch.randn(2, 3, 64, 64)
    assert model(x).shape == (2, 1, 64, 64)
