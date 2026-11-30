import time
import jax
import jax.numpy as jnp
from second_order_opt.muon import init_muon, step_muon
from second_order_opt.shampoo import init_shampoo, step_shampoo


@jax.jit
def step_adamw(params, grads, m, v, step, lr=0.05, b1=0.9, b2=0.999, eps=1e-8):
    next_step = step + jnp.int32(1)
    m = b1 * m + (1.0 - b1) * grads
    v = b2 * v + (1.0 - b2) * (grads * grads)
    m_hat = m / (1.0 - jnp.power(b1, next_step.astype(jnp.float32)))
    v_hat = v / (1.0 - jnp.power(b2, next_step.astype(jnp.float32)))
    new_params = params - lr * m_hat / (jnp.sqrt(v_hat) + eps)
    return new_params, m, v, next_step


def run_benchmark():
    m_dim, n_dim = 64, 48
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(123), 3)

    # Ill-conditioned Kronecker curvature: kappa(A) * kappa(B) = 100 * 100 = 10,000
    u_left, _ = jnp.linalg.qr(jax.random.normal(k1, (m_dim, m_dim)))
    u_right, _ = jnp.linalg.qr(jax.random.normal(k2, (n_dim, n_dim)))
    a_mat = (u_left * jnp.geomspace(1.0, 100.0, m_dim)[None, :]) @ u_left.T
    b_mat = (u_right * jnp.geomspace(1.0, 100.0, n_dim)[None, :]) @ u_right.T

    w0 = jax.random.normal(k3, (m_dim, n_dim), dtype=jnp.float32)

    def loss_fn(w):
        return 0.5 * jnp.sum((a_mat @ w @ b_mat) * w)

    grad_fn = jax.jit(jax.grad(loss_fn))
    checkpoints = [0, 50, 100, 200, 300]

    # 1. AdamW
    w_adam = w0
    m_adam = jnp.zeros_like(w0)
    v_adam = jnp.zeros_like(w0)
    t_adam = jnp.zeros((), dtype=jnp.int32)
    adam_losses = {0: float(loss_fn(w_adam))}
    t0 = time.perf_counter()
    for step in range(1, 301):
        w_adam, m_adam, v_adam, t_adam = step_adamw(
            w_adam, grad_fn(w_adam), m_adam, v_adam, t_adam, lr=0.05
        )
        if step in checkpoints:
            adam_losses[step] = float(loss_fn(w_adam))
    jax.block_until_ready(w_adam)
    adam_ms = ((time.perf_counter() - t0) / 300.0) * 1000.0

    # 2. Muon
    w_muon = w0
    s_muon = init_muon(w_muon)
    muon_losses = {0: float(loss_fn(w_muon))}
    t0 = time.perf_counter()
    for step in range(1, 301):
        w_muon, s_muon = step_muon(w_muon, grad_fn(w_muon), s_muon, lr=0.04)
        if step in checkpoints:
            muon_losses[step] = float(loss_fn(w_muon))
    jax.block_until_ready(w_muon)
    muon_ms = ((time.perf_counter() - t0) / 300.0) * 1000.0

    # 3. Shampoo
    w_shampoo = w0
    s_shampoo = init_shampoo(w_shampoo)
    shampoo_losses = {0: float(loss_fn(w_shampoo))}
    t0 = time.perf_counter()
    for step in range(1, 301):
        w_shampoo, s_shampoo = step_shampoo(w_shampoo, grad_fn(w_shampoo), s_shampoo, lr=0.08)
        if step in checkpoints:
            shampoo_losses[step] = float(loss_fn(w_shampoo))
    jax.block_until_ready(w_shampoo)
    shampoo_ms = ((time.perf_counter() - t0) / 300.0) * 1000.0

    print(f"Ill-Conditioned Matrix Quadratic Benchmark (Condition Number kappa = 10,000, shape {m_dim}x{n_dim})")
    print(f"{'Optimizer':<10} | {'Step 0':>10} | {'Step 50':>10} | {'Step 100':>10} | {'Step 200':>10} | {'Step 300':>10} | {'ms/step':>8}")
    print("-" * 84)
    for name, hist, ms in [
        ("AdamW", adam_losses, adam_ms),
        ("Muon", muon_losses, muon_ms),
        ("Shampoo", shampoo_losses, shampoo_ms),
    ]:
        print(
            f"{name:<10} | {hist[0]:>10.4e} | {hist[50]:>10.4e} | {hist[100]:>10.4e} | "
            f"{hist[200]:>10.4e} | {hist[300]:>10.4e} | {ms:>8.3f}"
        )


if __name__ == "__main__":
    run_benchmark()