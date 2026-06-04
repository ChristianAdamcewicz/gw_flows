from collections.abc import Sequence

import jax
import jax.numpy as jnp

import equinox as eqx
import paramax

from typing import ClassVar
from jaxtyping import Float, Array, ArrayLike, PRNGKeyArray

from flowjax.bijections import AbstractBijection
from flowjax.distributions import AbstractDistribution
from flowjax.utils import arraylike_to_array, merge_cond_shapes

### Loss functions ###

class WeightedMaximumLikelihoodLoss:
    """
    Like flowjax.train.losses.MaximumLikelihoodLoss, but with weights for samples
    """
    weight_norm: bool

    def __init__(self, weight_norm=True):
        self.weight_norm = weight_norm

    @eqx.filter_jit
    def __call__(
        self,
        params: AbstractDistribution,
        static: AbstractDistribution,
        x: Array,
        weight: Array | None = None,
        condition: Array | None = None,
        key: PRNGKeyArray | None = None,
    ) -> Float[Array, ""]:
        """Compute the loss. Key is ignored (for consistency of API)."""
        dist = paramax.unwrap(eqx.combine(params, static))
        log_npe_prob = dist.log_prob(x, condition)
        if self.weight_norm:
            weight = weight / jnp.sum(weight)
        return jnp.nan_to_num(-jnp.mean(weight * log_npe_prob), nan=jnp.inf)


class MultiSetWeightedMaximumLikelihoodLoss:
    """
    Like WeightedMaximumLikelihoodLoss, but allows for multiple sample sets
    """
    def __init__(self, n_sets=2, weight_norm=True):
        self.n_sets = n_sets
        self.weight_norm = weight_norm

    @eqx.filter_jit
    def __call__(
        self,
        params: AbstractDistribution,
        static: AbstractDistribution,
        x: Array,
        weight: Array,
        log_target_prob: Array,
        set_number: Array,
        key: PRNGKeyArray | None = None,
    ) -> Float[Array, ""]:
        """Compute the loss. Key is ignored (for consistency of API)."""
        dist = paramax.unwrap(eqx.combine(params, static))
        log_npe_prob = dist.log_prob(x, None)
        z = weight * (log_target_prob - log_npe_prob)

        L = jnp.array([])
        inv_var = jnp.array([])
        for i in range(self.n_sets):
            in_set = set_number == i
            n_i = jnp.sum(in_set)
            if self.weight_norm:
                w_norm_i = jnp.sum(weight * in_set)
            else:
                w_norm_i = 1
            z_i = z * in_set / w_norm_i
            L = jnp.append(L, jnp.sum(z_i) / n_i)
            inv_var = jnp.append(inv_var, (n_i*(1-n_i)) / (jnp.sum(z_i**2) - jnp.sum(z_i)**2/n_i))
        total_inv_var = jnp.sum(inv_var)

        loss = jnp.sum(inv_var / total_inv_var * L)

        return jnp.nan_to_num(loss, nan=jnp.inf)

### Bijections ###

class SinhArcsinh(AbstractBijection):
    """
    SinhArcsinh bijection
    """
    shape: tuple[int, ...] = ()
    cond_shape: ClassVar[None] = None
    delta: Array | paramax.AbstractUnwrappable[Array]
    epsilon: Array | paramax.AbstractUnwrappable[Array]

    def __init__(
            self,
            delta: ArrayLike = 0., 
            epsilon: ArrayLike = 0.
    ):
        self.delta = paramax.Parameterize(jnp.exp, arraylike_to_array(delta))
        self.epsilon = arraylike_to_array(epsilon)
        self.shape = self.epsilon.shape

    def transform_and_log_det(self, x, condition=None):
        delta = self.delta
        epsilon = self.epsilon
        
        asinh_x = jnp.asinh(x)
        arg = delta * asinh_x - epsilon
        y = jnp.sinh(arg)
        
        log_det = jnp.log(delta) + jnp.log(jnp.cosh(arg)) - 0.5 * jnp.log1p(x**2)
        
        return y, jnp.sum(log_det)

    def inverse_and_log_det(self, y, condition=None):
        delta = self.delta
        epsilon = self.epsilon
        
        asinh_y = jnp.asinh(y)
        arg = (asinh_y + epsilon) / delta
        x = jnp.sinh(arg)
        
        log_det = jnp.log(jnp.cosh(arg)) - jnp.log(delta) - 0.5 * jnp.log1p(y**2)
        
        return x, jnp.sum(log_det)

### Distributions ###

class JointDistribution(AbstractDistribution):
    """
    Class for creating joint distributions from multiple flowjax AbstractDistributions
    """
    shape: tuple[int, ...]
    cond_shape: tuple[int, ...] | None
    distributions: Sequence[AbstractDistribution]
    axis: int

    def __init__(self, distributions: list[AbstractDistribution], axis: int=0):
        self.axis = axis
        self.distributions = distributions

        shapes = [b.shape for b in distributions]
        #check_shapes_match(shapes)

        self.shape = shapes[0][:axis] + (len(distributions),) + shapes[0][axis:]
        self.cond_shape = merge_cond_shapes([b.cond_shape for b in distributions])

    def _log_prob(self, x, condition=None):
        x_parts = self._split_and_squeeze(x)
        log_probs = [
            d._log_prob(x, condition)
            for d, x in zip(self.distributions, x_parts, strict=True)
        ]
        return sum(log_probs)

    def _sample(self, key, condition=None):
        keys = jax.random.split(key, len(self.distributions))
        samples = [
            d._sample(k, condition)
            for k, d in zip(keys, self.distributions, strict=True)
        ]
        return jnp.hstack(samples)

    def _split_and_squeeze(self, array: Array):
        arrays = jnp.split(array, len(self.distributions), axis=self.axis)
        return (a.squeeze(axis=self.axis) for a in arrays)
    