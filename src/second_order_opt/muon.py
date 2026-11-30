from functools import partial
from typing import NamedTuple
import jax
import jax.numpy as jnp


class MuonState(NamedTuple):
    momentum: jax.Array  # [M, N] float32
    step: jax.Array      # scalar int32


@partial(jax.jit, static_argnames=("steps",))
def newton_schulz_orthogonalize(
    grad_mat: jax.Array,  # [M, N]
    steps: int = 5,
    eps: float = 1e-7,
) -> jax.Array:
    """
    Approximates the nearest semi-orthogonal matrix U @ V^T via a 5-step quintic
    Newton-Schulz iteration in float32 without explicit SVD:
        X_{k+1} = a * X_k + b * (X_k @ X_k^T) @ X_k + c * (X_k @ X_k^T)^2 @ X_k
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad_mat.astype(jnp.float32)

    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T

    norm = jnp.linalg.norm(x) + eps
    x = x / norm

    def body_fn(_, curr_x):
        gram = curr_x @ curr_x.T
        gram2 = gram @ gram
        return a * curr_x + b * (gram @ curr_x) + c * (gram2 @ curr_x)

    x = jax.lax.fori_loop(0, steps, body_fn, x)

    if transposed:
        x = x.T
    return x


def init_muon(params: jax.Array) -> MuonState:
    """Initializes zero momentum buffer for a 2D parameter matrix."""
    return MuonState(
        momentum=jnp.zeros_like(params, dtype=jnp.float32),
        step=jnp.zeros((), dtype=jnp.int32),
    )


@partial(jax.jit, static_argnames=("nesterov", "ns_steps"))
def step_muon(
    params: jax.Array,
    grads: jax.Array,
    state: MuonState,
    lr: float = 0.02,
    beta: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    weight_decay: float = 0.0,
) -> tuple[jax.Array, MuonState]:
    """
    Pure functional Muon update step with aspect-ratio RMS scaling sqrt(max(1, M / N)).
    """
    g = grads.astype(jnp.float32)
    new_momentum = beta * state.momentum + (1.0 - beta) * g
    update_buf = (1.0 - beta) * g + beta * new_momentum if nesterov else new_momentum

    ortho_update = newton_schulz_orthogonalize(update_buf, steps=ns_steps)

    # Scale update to maintain consistent RMS magnitude across rectangular layers
    rows, cols = params.shape
    rms_scale = jnp.sqrt(jnp.maximum(1.0, rows / cols))

    decayed_params = params.astype(jnp.float32) * (1.0 - lr * weight_decay)
    new_params = (decayed_params - lr * rms_scale * ortho_update).astype(params.dtype)

    new_state = MuonState(momentum=new_momentum, step=state.step + jnp.int32(1))
    return new_params, new_state