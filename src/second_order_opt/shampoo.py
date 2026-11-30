from typing import NamedTuple
import jax
import jax.numpy as jnp


class ShampooState(NamedTuple):
    left_precond: jax.Array   # [M, M] float32
    right_precond: jax.Array  # [N, N] float32
    momentum: jax.Array       # [M, N] float32
    step: jax.Array           # scalar int32


@jax.jit
def matrix_inv_fourth_root(
    spd_mat: jax.Array,  # [D, D] symmetric positive semi-definite
    eps: float = 1e-6,
) -> jax.Array:
    """
    Computes (spd_mat + eps * I)^(-1/4) via symmetric eigendecomposition (eigh)
    with explicit Tikhonov damping for guaranteed numerical stability.
    """
    dim = spd_mat.shape[0]
    sym_mat = 0.5 * (spd_mat + spd_mat.T) + eps * jnp.eye(dim, dtype=jnp.float32)
    eigvals, eigvecs = jnp.linalg.eigh(sym_mat)
    inv_quarter = jnp.power(jnp.maximum(eigvals, eps), -0.25)
    return (eigvecs * inv_quarter[None, :]) @ eigvecs.T


def init_shampoo(params: jax.Array) -> ShampooState:
    """Initializes left [M, M] and right [N, N] Kronecker statistics buffers."""
    rows, cols = params.shape
    return ShampooState(
        left_precond=jnp.zeros((rows, rows), dtype=jnp.float32),
        right_precond=jnp.zeros((cols, cols), dtype=jnp.float32),
        momentum=jnp.zeros((rows, cols), dtype=jnp.float32),
        step=jnp.zeros((), dtype=jnp.int32),
    )


@jax.jit
def step_shampoo(
    params: jax.Array,
    grads: jax.Array,
    state: ShampooState,
    lr: float = 0.05,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-6,
    weight_decay: float = 0.0,
) -> tuple[jax.Array, ShampooState]:
    """
    Pure functional Shampoo update:
        L_t = beta2 * L_{t-1} + (1 - beta2) * (G_t @ G_t^T)
        R_t = beta2 * R_{t-1} + (1 - beta2) * (G_t^T @ G_t)
        W_{t+1} = W_t - lr * (L_t + eps I)^(-1/4) @ M_t @ (R_t + eps I)^(-1/4)
    """
    g = grads.astype(jnp.float32)
    next_step = state.step + jnp.int32(1)

    new_left = beta2 * state.left_precond + (1.0 - beta2) * (g @ g.T)
    new_right = beta2 * state.right_precond + (1.0 - beta2) * (g.T @ g)
    new_mom = beta1 * state.momentum + (1.0 - beta1) * g

    # Bias-corrected statistics
    bc1 = 1.0 - jnp.power(beta1, next_step.astype(jnp.float32))
    bc2 = 1.0 - jnp.power(beta2, next_step.astype(jnp.float32))

    m_hat = new_mom / bc1
    l_hat = new_left / bc2
    r_hat = new_right / bc2

    l_inv_quarter = matrix_inv_fourth_root(l_hat, eps=eps)
    r_inv_quarter = matrix_inv_fourth_root(r_hat, eps=eps)

    precond_grad = l_inv_quarter @ m_hat @ r_inv_quarter

    decayed_params = params.astype(jnp.float32) * (1.0 - lr * weight_decay)
    new_params = (decayed_params - lr * precond_grad).astype(params.dtype)

    new_state = ShampooState(
        left_precond=new_left,
        right_precond=new_right,
        momentum=new_mom,
        step=next_step,
    )
    return new_params, new_state