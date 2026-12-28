import torch
from unittest.mock import MagicMock
from src.LanPaint.lanpaint import LanPaint


def test_langevin_dynamics_uses_first_order_scheme() -> None:
    """The second-order damped-oscillator scheme is disabled; langevin_dynamics
    always runs the first-order (overdamped) scheme, whose state carries no
    velocity and whose output stays finite."""
    torch.manual_seed(0)
    # Setup minimal LanPaint instance
    lp = LanPaint(Model=MagicMock(), NSteps=10, Friction=1.0, Lambda=1.0, Beta=1.0, StepSize=0.1)
    # Dummy inputs
    # Shape: (Batch, Channel, Height, Width)
    x_t = torch.randn(1, 4, 8, 8)
    lp.img_dim_size = 4
    mask = torch.zeros_like(x_t)
    # Simple score function
    def score(x):
        return torch.zeros_like(x)
    step_size = torch.tensor([0.1])
    # (sigma, abt, flow_t)
    current_times = (torch.tensor([0.5]), torch.tensor([0.5]), torch.tensor([0.5]))
    # Execute langevin_dynamics (first-order overdamped scheme directly)
    x_out, args_out = lp.langevin_dynamics(x_t, score, mask, step_size, current_times)
    assert hasattr(args_out, "v")
    assert hasattr(args_out, "C")
    assert hasattr(args_out, "x0")
    assert args_out.v is None  # first-order scheme: no velocity state
    assert args_out[1] is args_out.C
    assert args_out[2] is args_out.x0
    # Verify result is finite (the overdamped update is numerically robust)
    assert torch.isfinite(x_out).all(), "Output contains NaNs"


def test_midpoint_trajectory_matches_e17fda2() -> None:
    # CPU reference captured from e17fda2 with interior masks (no endpoint fixes).
    engine = LanPaint(None, NSteps=3, Friction=1.0, Lambda=5.0, Beta=1.0, StepSize=0.15)
    engine.img_dim_size = 2
    mask = torch.tensor([[0.25, 0.5, 0.75]])
    times = (torch.tensor([1.0]), torch.tensor([0.5]), torch.tensor([0.5]))
    step = torch.tensor([[0.075]])
    x = torch.tensor([[0.5, -0.75, 1.0]])
    expected = torch.tensor([
        [0.10458216, -0.79552853, 0.79503000],
        [-0.38579747, -0.71321821, 0.91926038],
        [-1.01210880, -0.17581522, 0.93567157],
    ])
    state = None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(106)
        for row in expected:
            x, state = engine.langevin_dynamics(x, lambda t: -0.25 * t, mask, step, times, args=state)
            torch.testing.assert_close(x[0], row, atol=1e-6, rtol=0)
        torch.testing.assert_close(state.C, torch.tensor([[-0.58669907, -1.18864477, 1.93629026]]))
        # One full step and two pairs of half steps consume five Gaussian draws.
        rng = torch.get_rng_state()
        torch.manual_seed(106)
        for _ in range(5):
            torch.randn_like(x)
        assert torch.equal(torch.get_rng_state(), rng)
