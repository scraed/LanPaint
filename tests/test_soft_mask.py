"""Soft (feathered / greyscale) masks stay continuous through the LanPaint+ sampler.

lp-catchup keeps `latent_mask = 1 - denoise_mask` unthresholded: the
`denoise_mask > 0.5` binarization master applies is gone, and LanPaint derives
Beta, the guidance and the dynamics coefficients from the fractional mask values
(`mask ** MaskPower`). A soft mask therefore interpolates between keep and repaint
instead of collapsing to a binary mask at 0.5.
"""
from types import SimpleNamespace

import pytest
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

    feather = torch.full_like(denoise_mask, 0.0002, dtype=torch.float16)
    inpaint(inpaint.latent_image, torch.tensor([0.5]), denoise_mask=feather)
    torch.testing.assert_close(inpaint.PaintMethod.latent_mask, 1 - feather.float(), rtol=0, atol=0)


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
    # SDXL: removing the interior 1e-4 changes guide from 1.00182 to 0.9943.
    assert keep(0.105, 1 / (1 + 14**2))


def test_hard_endpoints_are_exact_across_the_noise_schedule() -> None:
    mask = torch.tensor([0., 0.0002, 0.5, 1.], dtype=torch.float16)
    abt = torch.tensor([0., 4.897345e-8, 0.5, 1.])[:, None]
    beta = _engine().compute_beta(mask, abt)
    assert torch.isfinite(beta).all()
    assert (beta[:, 0] == 0).all() and (beta[:, -1] == 1).all()
    assert (beta[0, 1:3] == 1).all() and (beta[-1, 1:3] == 0).all()
    assert 0 < beta[2, 1] < beta[2, 2] < 1


class _Denoiser:
    """Linear denoiser with VE and rectified-flow noise scaling."""

    def __init__(self, model_type="V_PREDICTION"):
        self.inner_model = SimpleNamespace(model_type=model_type, model_sampling=self)
        self.seen = []
        self.noise_scale = 0.0

    def noise_scaling(self, sigma, noise, latent_image, max_denoise=False):
        if self.inner_model.model_type == nodes.ModelType.FLOW:
            return sigma * (self.noise_scale * noise) + (1 - sigma) * latent_image
        scale = (1 + sigma.square()).sqrt() if max_denoise else sigma
        return latent_image + noise * scale

    def inverse_noise_scaling(self, sigma, latent):
        return latent

    def __call__(self, x, sigma, **kwargs):
        self.seen.append(x.clone())
        return x / (1 + sigma.view(-1, 1, 1, 1).square())


def _paint(model, x, sigma, steps, noise=1.0):
    sampler = nodes.KSamplerX0Inpaint(model, torch.tensor([sigma.max(), 0.0]))
    sampler.latent_image = torch.full_like(x, 3.)
    sampler.noise = torch.full_like(x, noise)
    sampler.LanPaint_early_stop = 0
    sampler.LanPaint_min_step_frac = 0.0
    sampler.PaintMethod = LanPaintEngine(
        model, steps, 15., 5., 1., 0.15, IS_FLOW=model.inner_model.model_type == nodes.ModelType.FLOW,
    )
    mask = torch.tensor([1., 0.5, 0.]).expand_as(x)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(106)
        return sampler(x, sigma, denoise_mask=mask)


def test_ztsnr_hole_and_batched_ve_replacement() -> None:
    x = torch.full((2, 1, 1, 3), -2.)
    sigma = torch.tensor([4517., 0.5])
    out = _paint(_Denoiser(), x, sigma, steps=0)
    torch.testing.assert_close(x.flatten(), torch.tensor([-2., 4520., 4520., -2., -2., 3.5]))
    torch.testing.assert_close(out[..., 0].flatten(), -2 / (1 + sigma.square()), atol=0, rtol=1e-6)
    assert (out[..., 2] == 3).all()


def test_zero_sigma_row_stays_fixed_during_active_batch() -> None:
    x = torch.full((2, 1, 1, 3), -2.)
    model = _Denoiser()
    out = _paint(model, x, torch.tensor([1., 0.]), steps=3)
    assert len(model.seen) == 4 and torch.isfinite(out).all()
    for value in [*model.seen, x, out]:
        torch.testing.assert_close(value[1].flatten(), torch.tensor([-2., -2., 3.]))


@pytest.mark.parametrize("sigma, steps", [(0., 3), (14., 0)])
def test_inactive_steps_skip_dynamics_and_stopper(monkeypatch, sigma, steps) -> None:
    def unexpected(*args, **kwargs):
        pytest.fail("inactive steps should only replace and denoise")

    monkeypatch.setattr(LanPaintEngine, "_iterate", unexpected)
    model = _Denoiser()
    x = torch.full((1, 1, 1, 3), -2.)
    out = _paint(model, x, torch.tensor([sigma]), steps)
    assert len(model.seen) == 1 and torch.isfinite(out).all()
    assert x.flatten()[-1] == 3 + sigma and out.flatten()[-1] == 3


def test_flow_at_one_with_zero_noise_scale() -> None:
    model = _Denoiser(nodes.ModelType.FLOW)
    x = torch.full((1, 1, 1, 3), -2.)
    out = _paint(model, x, torch.tensor([1.]), steps=3)
    assert len(model.seen) == 4 and torch.isfinite(out).all()
    torch.testing.assert_close(model.seen[0].flatten(), torch.tensor([-2., 0., 0.]))


def test_fp16_ve_direct_writeback_stays_finite() -> None:
    model = _Denoiser()
    x = torch.full((1, 1, 1, 3), -2., dtype=torch.float16)
    reference = _Denoiser()
    expected = _paint(reference, x.float(), torch.tensor([20000.]), steps=2, noise=4.)
    out = _paint(model, x, torch.tensor([20000.], dtype=torch.float16), steps=2, noise=4.)
    assert len(model.seen) == len(reference.seen) == 3
    for actual, full_precision in zip(model.seen, reference.seen):
        torch.testing.assert_close(actual, full_precision, atol=0, rtol=0)
    torch.testing.assert_close(out, expected.half(), atol=0, rtol=0)
    assert torch.isfinite(x).all() and torch.isfinite(out).all()


def _sample_ve(model, sigma):
    model.model_patcher = SimpleNamespace(
        LanPaint_NumSteps=3, LanPaint_Friction=15., LanPaint_Lambda=5., LanPaint_Beta=1.,
        LanPaint_StepSize=0.15, LanPaint_cfg_BIG=1., LanPaint_EarlyStop=0,
    )
    sampler = nodes.KSAMPLER()
    sampler.inpaint_options = sampler.extra_options = {}
    sampler.max_denoise = lambda *args: True
    sampler.sampler_function = lambda paint, x, sigmas, extra_args, **kw: paint(x, sigmas[:1], **extra_args)
    noise = torch.full((1, 1, 1, 2), 4., dtype=torch.float16)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(106)
        return sampler.sample(model, torch.tensor([sigma, 0.], dtype=noise.dtype), {}, None, noise,
                              latent_image=torch.full_like(noise, 3.), denoise_mask=torch.tensor([[[[1., 0.]]]]))


def test_fp16_max_denoise_and_active_iterations_use_fp32() -> None:
    model = _Denoiser()
    out = _sample_ve(model, 20000.)
    assert len(model.seen) == 4
    torch.testing.assert_close(model.seen[0].flatten(), torch.tensor([80003., 80003.]))
    assert all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in model.seen)
    assert out.dtype == torch.float16 and torch.isfinite(out).all()
    assert out.flatten()[0] != 3 and out.flatten()[1] == 3


@pytest.mark.parametrize("sigma", [float("inf"), float("nan")])
def test_nonfinite_ve_sigma_rejected_before_scaling(sigma) -> None:
    model = _Denoiser()
    model.noise_scaling = lambda *args: pytest.fail("invalid sigma reached noise_scaling")
    with pytest.raises(ValueError, match="VE sigma must be finite"):
        _sample_ve(model, sigma)
    with pytest.raises(ValueError, match="VE sigma must be finite"):
        _paint(model, torch.zeros(1, 1, 1, 3), torch.tensor([sigma]), steps=3)
