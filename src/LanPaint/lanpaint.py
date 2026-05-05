import torch
from functools import partial
from .earlystop import LanPaintEarlyStopper
from .types import LangevinState

class LanPaint():
    def __init__(self, Model, NSteps, Friction, Lambda, Beta, StepSize, MaskPower=2.0, IS_FLUX = False, IS_FLOW = False, EarlyStopThreshold = 0.0, EarlyStopPatience = 1, EarlyStopHook = None):
        self.n_steps = NSteps
        self.chara_lamb = Lambda
        self.IS_FLUX = IS_FLUX
        self.IS_FLOW = IS_FLOW
        self.step_size = StepSize
        self.inner_model = Model
        self.friction = Friction
        self.chara_beta = Beta
        self.mask_power = MaskPower
        self.img_dim_size = None
        self.early_stop_threshold = EarlyStopThreshold
        self.early_stop_patience = EarlyStopPatience
        self.early_stop_hook = EarlyStopHook

    def add_none_dims(self, array):
        # Create a tuple with ':' for the first dimension and 'None' repeated num_nones times
        index = (slice(None),) + (None,) * (self.img_dim_size-1)
        return array[index]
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
    def __call__(self, x, latent_image, noise, sigma, latent_mask, current_times, model_options, seed, n_steps=None):
        self.img_dim_size = len(x.shape)
        self.latent_image = latent_image
        self.noise = noise
        if torch.mean(torch.abs(self.noise)) < 1e-8:
            self.noise = torch.randn_like(self.noise)
        if n_steps is None:
            n_steps = self.n_steps
        return self.LanPaint(x, sigma, latent_mask, current_times, n_steps, model_options, seed, self.IS_FLUX, self.IS_FLOW)
    def LanPaint(self, x, sigma, latent_mask, current_times, n_steps, model_options, seed, IS_FLUX, IS_FLOW):
        input_x = x
        VE_Sigma, abt, Flow_t = current_times

        
        step_size = self.step_size * (1 - abt)
        step_size = self.add_none_dims(step_size)
        # self.inner_model.inner_model.scale_latent_inpaint returns variance exploding x_t values
        # This is the replace step
        def scale_latent_inpaint(x, sigma, noise, latent_image):
            return self.inner_model.inner_model.model_sampling.noise_scaling(sigma.reshape([sigma.shape[0]] + [1] * (len(noise.shape) - 1)), noise, latent_image)


        Beta = self.compute_beta(latent_mask, abt)
        guide = (1 + self.chara_lamb) * Beta
        latent_x_mask = (guide >=1).float()
        x = x * (1 - latent_x_mask) +  scale_latent_inpaint(x=x, sigma=sigma, noise=self.noise, latent_image=self.latent_image)* latent_x_mask
        


        if IS_FLUX or IS_FLOW:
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

        if IS_FLUX or IS_FLOW:
            x = x_t / ( self.add_none_dims(abt)**0.5 + (1-self.add_none_dims(abt))**0.5 )
        else:
            x = x_t * ( 1+self.add_none_dims(VE_Sigma)**2 )**0.5 # switch to variance perserving x_t values
        ############ LanPaint Iterations End ###############
        # out is x_0

        out, _ = self.unpack_model_output(
            self.inner_model(x, sigma, model_options=model_options, seed=seed)
        )
        out = out * (1-latent_x_mask) + self.latent_image * latent_x_mask

        input_x.copy_(x)
        return out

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

        Beta = self.compute_beta(mask, abt)

        #score_x = -(x_t - x_0)
        #score_y =  - (1 + lamb) * ( x_t - y )  + lamb * (x_t - x_0_BIG)  
        #return score_x * (1 - mask) + score_y * mask

        guide = (1 + lamb) * Beta

        #score = - (1 + lamb) * ( Beta* (x_t - y ) + (1-Beta) * (x_t - x_0) )  + lamb * (x_t - x_0)  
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
        #Sigma = self.chara_lamb / (mask**2 + 1e-4) - self.chara_lamb
        mask_powered = torch.pow(mask, self.mask_power)
        Sigma = (1 + 2 * self.chara_lamb) * (1 - mask_powered) / (mask_powered + 1e-4)
        Beta = (1 - abt) / (1 - abt + abt * Sigma)
        return Beta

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

        # args is (v, C, x0); v can be None if we fell back to the overdamped update.
        return x_t, state

    def prepare_step_size(self, current_times, step_size, mask):
        # -------------------------------------------------------------------------
        # Unpack current times parameters (sigma and abt)
        sigma, abt, flow_t = current_times
        sigma = self.add_none_dims(sigma)
        abt = self.add_none_dims(abt)
        # Use a unified dt across branches.
        # Keep the historical convention where the dynamics uses dt/2 in several places.
        dt = 2 * step_size
        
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
        return sigma, abt, dt / 2, Gamma, A, D



