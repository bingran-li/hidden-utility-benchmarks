"""Property model of docs/human/TASKS.md §3.1 (reference implementation, not a benchmark requirement).

One independent GP per property; input: one-hot; Matern-5/2 kernel with isotropic length scale
(bounds [0.1, 10], start 1.0) and output variance (start 1.0); noise variance fixed at 1e-6 (in
standardised-output units); hyper-parameters by maximum marginal likelihood after every
evaluation (BoTorch `fit_gpytorch_mll`, L-BFGS-B, no priors, single start + BoTorch's own retry);
outputs standardised with all observed data at every fit (BoTorch `Standardize`: mean, sample std);
posterior returned on the original scale.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.constraints import GreaterThan, Interval
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood

NOISE_VAR = 1e-6
LENGTHSCALE_BOUNDS = (0.1, 10.0)
DTYPE = torch.double


class FittedGP:
    def __init__(self, model, n_warnings: int):
        self.model = model
        self.n_warnings = n_warnings

    def predict(self, X: np.ndarray):
        """Posterior mean and standard deviation of the latent function on the original scale."""
        with torch.no_grad():
            post = self.model.posterior(torch.as_tensor(X, dtype=DTYPE))
            mean = post.mean.squeeze(-1).numpy()
            var = post.variance.squeeze(-1).numpy()
        return mean, np.sqrt(np.maximum(var, 1e-12))

    @property
    def hyper(self) -> dict:
        k = self.model.covar_module
        return {"lengthscale": float(k.base_kernel.lengthscale.item()),
                "outputscale": float(k.outputscale.item()),
                "noise": float(self.model.likelihood.noise.item())}


def fit_gp(X: np.ndarray, y: np.ndarray, torch_seed: int) -> FittedGP:
    Xt = torch.as_tensor(np.asarray(X, float), dtype=DTYPE)
    Yt = torch.as_tensor(np.asarray(y, float), dtype=DTYPE).unsqueeze(-1)
    lik = GaussianLikelihood(noise_constraint=GreaterThan(1e-9))
    lik.noise = NOISE_VAR
    lik.noise_covar.raw_noise.requires_grad_(False)
    kern = ScaleKernel(MaternKernel(nu=2.5, lengthscale_constraint=Interval(*LENGTHSCALE_BOUNDS)))
    kern.base_kernel.lengthscale = 1.0
    kern.outputscale = 1.0
    model = SingleTaskGP(Xt, Yt, likelihood=lik, covar_module=kern, outcome_transform=Standardize(m=1))
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(torch_seed) % (2 ** 31))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit_gpytorch_mll(mll)
    model.eval()
    return FittedGP(model, len(caught))
