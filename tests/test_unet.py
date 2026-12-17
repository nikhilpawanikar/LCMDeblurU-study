"""The U-Net matches the paper's SimpleUNet exactly (structure, parameters, outputs)."""

import pytest
import torch
from torch import nn

from models.unet import SimpleUNet, build_model, convert_old_state_dict
from utils.compute import count_parameters
from utils.config import ConfigError, load_config


class OldSimpleUNet(nn.Module):
    """Verbatim copy of the June 2026 scripts' model (single_frame_baseline.py)."""

    def __init__(self, in_ch, out_ch, base=64):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_ch, base, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(base, base, 3, padding=1), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(base, base * 2, 3, stride=2, padding=1), nn.ReLU(),
                                   nn.Conv2d(base * 2, base * 2, 3, padding=1), nn.ReLU())
        self.up = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.conv3 = nn.Sequential(nn.Conv2d(base * 2, base, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(base, out_ch, 3, padding=1))

    def forward(self, x):
        x1 = self.conv1(x)
        x3 = self.up(self.conv2(x1))
        return self.conv3(torch.cat([x1, x3], dim=1))


@pytest.mark.parametrize("cin,expected", [(3, 368_515), (9, 371_971)])
def test_parameter_count_matches_paper_table4(cin, expected):
    assert count_parameters(SimpleUNet(cin)) == expected
    assert count_parameters(OldSimpleUNet(cin, 3)) == expected


@pytest.mark.parametrize("cin", [3, 9])
def test_same_function_as_old_code(cin):
    torch.manual_seed(0)
    old = OldSimpleUNet(cin, 3).eval()
    new = SimpleUNet(cin, output="direct").eval()
    new.load_state_dict(convert_old_state_dict(old.state_dict()))
    x = torch.rand(2, cin, 32, 48)
    with torch.no_grad():
        assert torch.equal(new(x), old(x))


def test_residual_adds_reference_frame():
    torch.manual_seed(0)
    d = SimpleUNet(9, output="direct").eval()
    r = SimpleUNet(9, output="residual").eval()
    r.load_state_dict(d.state_dict())
    x = torch.rand(1, 9, 16, 16)
    with torch.no_grad():
        assert torch.allclose(r(x), d(x) + x[:, :3])
    # neighbours are never added, only channels 0..2
    with torch.no_grad():
        for p in r.parameters():
            p.zero_()
        assert torch.equal(r(x), x[:, :3])


@pytest.mark.parametrize("levels", [1, 2, 3])
def test_deeper_networks_build_and_keep_size(levels):
    m = SimpleUNet(9, down_levels=levels, base_channels=16)
    x = torch.rand(1, 9, 64, 40)
    assert m(x).shape == (1, 3, 64, 40)
    assert count_parameters(SimpleUNet(9, down_levels=levels)) > (0 if levels == 1 else 371_971)


def test_refuses_bad_inputs():
    m = SimpleUNet(3, down_levels=2)
    with pytest.raises(ValueError, match="divisible by 4"):
        m(torch.rand(1, 3, 30, 32))
    with pytest.raises(ValueError, match="expected"):
        m(torch.rand(1, 9, 32, 32))
    with pytest.raises(ValueError):
        SimpleUNet(3, output="sideways")
    with pytest.raises(ValueError):
        SimpleUNet(3, down_levels=0)


def test_gradients_reach_every_parameter():
    m = SimpleUNet(9, down_levels=2, base_channels=8)
    m(torch.rand(2, 9, 32, 32)).abs().mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


@pytest.mark.parametrize("name,cin,params", [("baseline", 3, 368_515), ("configA", 9, 371_971),
                                             ("configB", 9, 371_971), ("configC", 9, 371_971)])
def test_build_from_configs(name, cin, params):
    cfg = load_config(f"configs/{name}.yaml")
    m = build_model(cfg)
    assert m.in_channels == cin and m.output == "residual" and m.down_levels == 1
    assert count_parameters(m) == params


def test_config_checks_output_and_depth():
    with pytest.raises(ConfigError, match="model.output"):
        load_config("configs/baseline.yaml", ["model.output=sideways"])
    with pytest.raises(ConfigError, match="down_levels"):
        load_config("configs/baseline.yaml", ["model.down_levels=0"])
    cfg = load_config("configs/baseline.yaml", ["model.down_levels=2"])
    assert build_model(cfg).down_levels == 2
