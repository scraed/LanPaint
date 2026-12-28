import torch
# from .utils import StochasticHarmonicOscillator  # second-order scheme, not used
from functools import partial
from .earlystop import LanPaintEarlyStopper
from .types import LangevinState


def working_float(value):
    if isinstance(value, torch.Tensor) and value.dtype in (torch.float16, torch.bfloat16):
        return value.float()
    return value


def ve_sigma(sigma):
    if not torch.isfinite(sigma).all():
        raise ValueError("VE sigma must be finite")
    return working_float(sigma)


def to_input_dtype(value, dtype):
    # A direct half-precision caller cannot store the full noisy VE state.
    # Saturate only at that boundary, never before the model or the next step.
    if dtype == torch.float16 and value.dtype != dtype:
        limit = torch.finfo(dtype).max
        value = value.clamp(-limit, limit)
    return value.to(dtype)


class LanPaint():
    def __init__(self, Model, NSteps, Friction, Lambda, Beta, StepSize, MaskPower=2.0, IS_FLUX = False, IS_FLOW = False, EarlyStopThreshold = 0.0, EarlyStopPatience = 1, EarlyStopHook = None, MinStepFrac = 0.0):
        self.n_steps = NSteps
        self.chara_lamb = Lambda
        self.IS_FLUX = IS_FLUX
        self.IS_FLOW = IS_FLOW
        self.step_size = StepSize
        self.inner_model = Model
        self.friction = Friction
        self.chara_beta = Beta
        self.mask_power = MaskPower
        self.min_step_frac = MinStepFrac
        self.img_dim_size = None
        self.early_stop_threshold = EarlyStopThreshold
        self.early_stop_patience = EarlyStopPatience
        self.early_stop_hook = EarlyStopHook

    def add_none_dims(self, array):
        # Broadcast to the latent's dimensionality. Identical to the tuple-index
        # form for scalar/[B] inputs; per-row (already broadcast) tensors pass
        # through unchanged.
        while array.ndim < self.img_dim_size:
            array = array.unsqueeze(array.ndim)
        return array
    def remove_none_dims(self, array):
        # Create a tuple with ':' for the first dimension and 'None' repeated num_nones times
        index = (slice(None),) + (0,) * (self.img_dim_size-1)
        return array[index]
    def unpack_model_output(self, output):
        # Some guider/model wrappers return one denoised latent, others return
        # both the normal and BIG-guidance denoised latents.
        if isinstance(output, (tuple, list)):
            if len(output) >= 2:
                return output[0], output[1]
            if len(output) == 1:
                return output[0], output[0]
            raise ValueError("Model output is empty")
        return output, output
    def __call__(self, x, latent_image, noise, sigma, latent_mask, current_times, model_options, seed, n_steps=None, current_times_audio=None, audio_indicator=None, audio_correction=None):
        self.img_dim_size = len(x.shape)
        if not (self.IS_FLUX or self.IS_FLOW):
            sigma = ve_sigma(sigma)
            noise = working_float(noise)
            latent_image = working_float(latent_image)
            current_times = tuple(working_float(t) for t in current_times)
        self.latent_image = latent_image
        self.noise = noise
        self.audio_indicator = audio_indicator
        self.current_times_audio = current_times_audio
        self.audio_correction = audio_correction
        if torch.mean(torch.abs(self.noise)) < 1e-8 and torch.any(sigma != 0):
            self.noise = torch.randn_like(self.noise)
        if n_steps is None:
            n_steps = self.n_steps
        return self.LanPaint(x, sigma, latent_mask, current_times, n_steps, model_options, seed, self.IS_FLUX, self.IS_FLOW)
    def LanPaint(self, x, sigma, latent_mask, current_times, n_steps, model_options, seed, IS_FLUX, IS_FLOW):
        input_x = x
        x = working_float(x)
        VE_Sigma, abt, Flow_t = current_times

        # MiniMax H3 AV packs: the audio rows of the flat pack run on their own
        # shifted sigma schedule (sigma_audio = time_shift_sigma(sigma_video,
        # shift_v, shift_a)). Blend the per-stream times so every downstream
        # consumer (x_t conversions, score, dynamics coefficients, replace
        # step) uses the audio schedule on the audio rows and the video
        # schedule elsewhere. Flow_t stays the video timestep -- the DiT
        # derives the audio schedule from it internally.
        replace_sigma = sigma
        if self.audio_indicator is not None and self.current_times_audio is not None:
            VE_a, abt_a, Flow_a = self.current_times_audio
            ai = self.audio_indicator
            VE_Sigma = VE_Sigma * (1 - ai) + VE_a * ai
            abt = abt * (1 - ai) + abt_a * ai
            replace_sigma = sigma * (1 - ai) + Flow_a * ai
            current_times = (VE_Sigma, abt, Flow_t)

        sampling = self.inner_model.inner_model.model_sampling
        s = self.add_none_dims(replace_sigma)
        per_row_flow = IS_FLUX or IS_FLOW or self.current_times_audio is not None
        if s.numel() == 1 or not per_row_flow:
            # A batch of VE sigmas still uses the model's native noise law.
            known = sampling.noise_scaling(s, self.noise, self.latent_image)
        else:
            # Per-row flow sigma (including packed MiniMax audio).
            ns = getattr(sampling, "noise_scale", 1.0)
            known = s * (ns * self.noise) + (1.0 - s) * self.latent_image

        Beta = self.compute_beta(latent_mask, self.add_none_dims(abt))
        guide = (1 + self.chara_lamb) * Beta
        latent_x_mask = guide >= 1
        x = torch.where(latent_x_mask, known, x)

        if n_steps > 0 and torch.any(abt < 1):
            x = self._iterate(x, latent_mask, current_times, n_steps, model_options, seed)

        out, _ = self.unpack_model_output(
            self.inner_model(x, sigma, model_options=model_options, seed=seed)
        )
        out = torch.where(latent_x_mask, self.latent_image, out)
        input_x.copy_(to_input_dtype(x, input_x.dtype))
        return out if IS_FLUX or IS_FLOW else to_input_dtype(out, input_x.dtype)

    def _iterate(self, x, latent_mask, current_times, n_steps, model_options, seed):
        VE_Sigma, abt, Flow_t = current_times
        # Above MinStepFrac the step size scales with the remaining noise
        # fraction (1 - abt); below it the step size is pinned at
        # StepSize*MinStepFrac and the inner-step count ramps down instead
        # (see KSamplerX0Inpaint.__call__). 0.0 disables the pin (the step
        # size keeps shrinking to zero as before).
        step_size = self.step_size * (1 - abt).clamp(min=self.min_step_frac)
        step_size = self.add_none_dims(step_size)
        if self.IS_FLUX or self.IS_FLOW:
            x_t = x * ( self.add_none_dims(abt)**0.5 + (1-self.add_none_dims(abt))**0.5 )
        else:
            x_t = x / ( 1+self.add_none_dims(VE_Sigma)**2 )**0.5 # switch to variance perserving x_t values

        ############ LanPaint Iterations Start ###############
        # after noise_scaling, noise = latent_image + noise * sigma, which is x_t in the variance exploding diffusion model notation for the known region.
        args = None
        stopper = LanPaintEarlyStopper.from_options(
            model_options=model_options if isinstance(model_options, dict) else None,
            latent_mask=latent_mask,
            abt=abt,
            default_threshold=self.early_stop_threshold,
            default_patience=self.early_stop_patience,
            default_distance_fn=self.early_stop_hook,
        )

        for i in range(n_steps):
            score_func = partial( self.score_model, y = self.latent_image, mask = latent_mask, abt = self.add_none_dims(abt), sigma = self.add_none_dims(VE_Sigma), tflow = self.add_none_dims(Flow_t), model_options = model_options, seed = seed )

            prev_args = args
            x_t_prev = x_t.detach() if (stopper is not None and stopper.has_custom_distance_fn) else None
            x_t_before = x_t if (stopper is not None and stopper.enabled) else None

            x_t, args = self.langevin_dynamics(x_t, score_func , latent_mask, step_size , current_times, args = args)  

            if stopper is not None:
                ctx = {
                    "step": i,
                    "steps_done": i + 1,
                    "n_steps": n_steps,
                    "mask": latent_mask,
                    "latent_image": self.latent_image,
                    "current_times": current_times,
                    "seed": seed,
                }
                if stopper.step(
                    i=i,
                    n_steps=n_steps,
                    x_t_before=x_t_before,
                    x_t_after=x_t,
                    x_t_prev_for_custom=x_t_prev,
                    prev_args=prev_args,
                    args=args,
                    ctx=ctx,
                ):
                    break

        if self.IS_FLUX or self.IS_FLOW:
            x = x_t / ( self.add_none_dims(abt)**0.5 + (1-self.add_none_dims(abt))**0.5 )
        else:
            x = x_t * ( 1+self.add_none_dims(VE_Sigma)**2 )**0.5 # switch to variance perserving x_t values
        ############ LanPaint Iterations End ###############
        return x

    def score_model(self, x_t, y, mask, abt, sigma, tflow, model_options, seed, inference = False):
        lamb = self.chara_lamb
        if self.IS_FLUX or self.IS_FLOW:
            # compute t for flow model, with a small epsilon compensating for numerical error.
            x = x_t / ( abt**0.5 + (1-abt)**0.5 ) # switch to Gaussian flow matching
            x_0, x_0_BIG = self.unpack_model_output(
                self.inner_model(x, self.remove_none_dims(tflow), model_options=model_options, seed=seed)
            )
        else:
            x = x_t * ( 1+sigma**2 )**0.5 # switch to variance exploding
            x_0, x_0_BIG = self.unpack_model_output(
                self.inner_model(x, self.remove_none_dims(sigma), model_options=model_options, seed=seed)
            )

        if getattr(self, "audio_correction", None) is not None:
            # The flat-grid model output for the audio rows is the slope-scaled
            # velocity estimate, which overshoots the true denoised audio by
            # sigma_v*slope/sigma_a. Pull the Langevin target back to the true
            # audio denoised: x0_true = x + c*(x0_flat - x), c = 1 on video rows
            # (video is untouched).
            x_0 = x + self.audio_correction * (x_0 - x)

        Beta = self.compute_beta(mask, abt)
        guide = (1 + lamb) * Beta
        score = - guide * (x_t - y) + (-1 + guide) * (x_t - x_0)
        return score
    def x0_evalutation(self, x_t, score):
        x0 = x_t + score(x_t)
        return x0
    def compute_beta(self, mask, abt):
        """
        Compute Beta used by both the score and step-size logic.
        Expects `mask` and `abt` broadcastable to the same shape.
        """
        mask = working_float(mask)
        abt = working_float(abt)
        mask_powered = torch.pow(mask, self.mask_power)
        Sigma = (1 + 2 * self.chara_lamb) * (1 - mask_powered) / (mask_powered + 1e-4)
        # Keep SoftPaint's epsilon only for interior weights. At zero noise
        # the known endpoint would otherwise be 0/0, and at high noise the
        # epsilon would incorrectly turn hard holes into known pixels.
        denominator = 1 - abt + abt * Sigma
        Beta = (1 - abt) / torch.where(denominator == 0, 1.0, denominator)
        return torch.where((mask == 0) | (mask == 1), mask, Beta)

    def langevin_dynamics(self, x_t, score, mask, step_size, current_times, args=None):
        # prepare the step size and time parameters
        with torch.autocast(device_type=x_t.device.type, dtype=torch.float32):
            step_sizes = self.prepare_step_size(current_times, step_size, mask)
            sigma, abt, dt, Gamma, A, D = step_sizes
        # print('mask',mask.device)
        if torch.mean(dt) <= 0.:
            return x_t, args
        # -------------------------------------------------------------------------
        # Compute the Langevin dynamics update in variance perserving notation
        # -------------------------------------------------------------------------
        #C = abt**0.5 * x0 / (1-abt)
        A = A * mask.new_ones(mask.shape)
        D = D * mask.new_ones(mask.shape)
        dt = dt * mask.new_ones(mask.shape)
        Gamma = Gamma * mask.new_ones(mask.shape)

        def Coef_C(x_t):
            x0 = self.x0_evalutation(x_t, score)
            C = (abt**0.5 * x0  - x_t )/ (1-abt) + A * x_t
            return C, x0
        # Second-order damped-oscillator update (position + velocity via
        # StochasticHarmonicOscillator) -- kept for reference, not used.
        # def advance_time(x_t, v, dt, Gamma, A, C, D):
        #     dtype = x_t.dtype
        #     with torch.autocast(device_type=x_t.device.type, dtype=torch.float32):
        #         osc = StochasticHarmonicOscillator(Gamma, A, C, D )
        #         x_t, v = osc.dynamics(x_t, v, dt )
        #     x_t = x_t.to(dtype)
        #     v = v.to(dtype)
        #     return x_t, v

        def advance_time_overdamped(x_t, dt, A, C, D):
            """
            Overdamped (Gamma -> infinity) limit:
                dx = -A x dt + C dt + D dW_t
            with C treated as constant over this substep.
            """
            dtype = x_t.dtype
            with torch.autocast(device_type=x_t.device.type, dtype=torch.float32):
                A_dt = A * dt
                exp_neg = torch.exp(-A_dt)

                eps = 1e-8
                abs_A = torch.abs(A)
                # k  = (1 - exp(-A dt)) / A  -> dt when A -> 0
                k = torch.where(abs_A < eps, dt, (-torch.expm1(-A_dt)) / A)
                # k2 = (1 - exp(-2 A dt)) / (2 A) -> dt when A -> 0
                k2 = torch.where(abs_A < eps, dt, (-torch.expm1(-2 * A_dt)) / (2 * A))

                mean = exp_neg * x_t + k * C
                var = (D ** 2) * k2
                noise = torch.randn_like(x_t) * torch.sqrt(torch.clamp(var, min=0.0))
                x_t = mean + noise
            return x_t.to(dtype)

        # Second-order damped-oscillator scheme (position + velocity) -- kept
        # for reference, not used.
        # def run_damped(x_t, args):
        #     if args is None:
        #         v = None
        #         C, x0 = Coef_C(x_t)
        #         x_t, v = advance_time(x_t, v, dt, Gamma, A, C, D)
        #     else:
        #         v = args.v
        #         C = args.C
        #         x_t, v = advance_time(x_t, v, dt/2, Gamma, A, C, D)
        #         C_new, x0 = Coef_C(x_t)
        #         v = v + Gamma**0.5 * ( C_new - C) *dt
        #         x_t, v = advance_time(x_t, v, dt/2, Gamma, A, C, D)
        #         C = C_new
        #     # args is (v, C, x0) for the next inner step.
        #     return x_t, LangevinState(v, C, x0)

        def run_overdamped(x_t, args):
            if args is None:
                C, x0 = Coef_C(x_t)
                x_t = advance_time_overdamped(x_t, dt, A, C, D)
            else:
                C = args.C
                x_t = advance_time_overdamped(x_t, dt / 2, A, C, D)
                C_new, x0 = Coef_C(x_t)
                x_t = x_t + (C_new - C) * dt
                x_t = advance_time_overdamped(x_t, dt / 2, A, C, D)
                C = C_new
            # args is (v, C, x0); v is None in the overdamped fallback.
            return x_t, LangevinState(None, C, x0)

        x_t, state = run_overdamped(x_t, args)

        # args is (v, C, x0); v is always None in the overdamped scheme.
        return x_t, state

    def prepare_step_size(self, current_times, step_size, mask):
        # -------------------------------------------------------------------------
        # Unpack current times parameters (sigma and abt)
        sigma, abt, flow_t = current_times
        sigma = self.add_none_dims(sigma)
        abt = self.add_none_dims(abt)
        # Use a unified dt across branches.
        # Keep the historical convention where the dynamics uses dt/2 in several places.
        # Zero-noise rows can share a batch with active rows. Supply finite
        # coefficients to the integrator, but advance those rows by zero.
        active = abt < 1
        dt = torch.where(active, 2 * step_size, 2.0)
        abt = torch.where(active, abt, 0.0)

        # -------------------------------------------------------------------------
        # Define friction parameter Gamma_hat for each branch.
        # Using sigma**0 provides a tensor of the proper device/dtype.

        # Unify Gamma_hat across branches.
        Gamma_hat = self.friction ** 2 * self.step_size / 0.1 * sigma**0
        # adjust dt to match denoise-addnoise steps sizes
        Gamma_hat /= 2.
        # Compute Beta so A can be a single expression.
        Beta = self.compute_beta(mask, abt)
        A_t = (1 + self.chara_lamb * Beta) / (1 - abt) * (dt / 2)


        A = A_t / (dt / 2)
        Gamma = Gamma_hat / (dt / 2)

        #D = (2 * (1 + sigma**2) )**0.5
        D = (2 * abt**0 )**0.5
        return sigma, abt, torch.where(active, dt / 2, 0.0), Gamma, A, D

