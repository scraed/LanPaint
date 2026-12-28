"""Soft (feathered / greyscale) masks stay continuous through the LanPaint+ sampler.

lp-catchup keeps `latent_mask = 1 - denoise_mask` unthresholded: the
`denoise_mask > 0.5` binarization master applies is gone, and LanPaint derives
Beta, the guidance and the dynamics coefficients from the fractional mask values
(`mask ** MaskPower`). A soft mask therefore interpolates between keep and repaint
instead of collapsing to a binary mask at 0.5.
"""
import torch

import LanPaint.src.LanPaint.nodes as nodes
from src.LanPaint.lanpaint import LanPaint as LanPaintEngine


class _FakePaint:
    n_steps = 3

    def __init__(self) -> None:
        self.latent_mask = None

    def __call__(self, x, latent_image, noise, sigma, latent_mask, current_times, model_options, seed, **kwargs):  # type: ignore[no-untyped-def]
        self.latent_mask = latent_mask.clone()
        return x


class _FakeInnerModel:
    model_type = "OTHER"


class _FakeWrap:
    inner_model = _FakeInnerModel()


def _engine():  # type: ignore[no-untyped-def]
    return LanPaintEngine(None, NSteps=1, Friction=15.0, Lambda=5.0, Beta=1.0, StepSize=0.15)


def test_soft_denoise_mask_reaches_paint_method_unthresholded() -> None:
    inpaint = nodes.KSamplerX0Inpaint(_FakeWrap(), torch.tensor([1.0, 0.5, 0.0]))
    inpaint.latent_image = torch.zeros(1, 4, 2, 2)
    inpaint.noise = torch.zeros(1, 4, 2, 2)
    inpaint.audio_indicator = None
    inpaint.audio_shifts = None
    inpaint.PaintMethod = _FakePaint()
    inpaint.LanPaint_early_stop = 0
    inpaint.LanPaint_min_step_frac = 1.0

    denoise_mask = torch.tensor([[[[0.0, 0.25], [0.5, 1.0]]]])
    inpaint(torch.zeros(1, 4, 2, 2), torch.tensor([0.5]), denoise_mask=denoise_mask)

    latent_mask = inpaint.PaintMethod.latent_mask
    assert torch.allclose(latent_mask, 1.0 - denoise_mask)
    assert torch.isclose(latent_mask[0, 0, 0, 1], torch.tensor(0.75))
    assert torch.isclose(latent_mask[0, 0, 1, 0], torch.tensor(0.5))


def test_compute_beta_keeps_soft_mask_continuous() -> None:
    engine = _engine()
    mask = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    abt = torch.tensor([0.5])
    beta = engine.compute_beta(mask, abt)
    assert torch.all(torch.isfinite(beta))
    assert torch.all((beta >= 0.0) & (beta <= 1.0))
    assert torch.all(beta[1:] > beta[:-1])
    assert 0.0 < beta[1] < beta[2] < beta[3] < 1.0
    # A hard mask only ever yields the two endpoints.
    hard = engine.compute_beta((mask > 0.5).float(), abt)
    assert torch.unique(hard).numel() == 2
    assert not torch.allclose(beta, hard)


def test_soft_mask_keep_gate_turns_on_at_the_noise_level_set_by_mask_value() -> None:
    engine = _engine()

    def keep(mask: float, abt: float) -> bool:
        beta = engine.compute_beta(torch.tensor([mask]), torch.tensor([abt]))
        return bool((1.0 + engine.chara_lamb) * beta >= 1.0)

    # Higher keep-weight masks switch to "keep" earlier in denoising; a hard
    # >0.5 threshold would make every value above 0.5 behave like 1.0.
    assert keep(1.0, 0.6) and not keep(0.75, 0.6)
    assert keep(0.75, 0.2) and not keep(0.5, 0.2)
    assert keep(0.5, 0.05) and not keep(0.25, 0.05)
