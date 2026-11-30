import jax
import jax.numpy as jnp
from second_order_opt.muon import newton_schulz_orthogonalize, init_muon, step_muon
from second_order_opt.shampoo import matrix_inv_fourth_root, init_shampoo, step_shampoo


def test_newton_schulz_orthogonality_rectangular():
    """
    Verifies that 5-step quintic Newton-Schulz produces semi-orthogonal matrices
    whose singular values cluster near 1.0 for both tall and wide matrices.
    """
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))

    # Wide matrix: [32, 64] -> U @ U^T approx I_32
    wide = jax.random.normal(k1, shape=(32, 64), dtype=jnp.float32)
    u_wide = newton_schulz_orthogonalize(wide, steps=5)
    assert u_wide.shape == (32, 64)
    gram_wide = u_wide @ u_wide.T
    err_wide = float(jnp.linalg.norm(gram_wide - jnp.eye(32)) / jnp.sqrt(32.0))
    assert err_wide < 0.25, f"Wide orthogonality normalized error too high: {err_wide:.4f}"

    # Tall matrix: [64, 32] -> U^T @ U approx I_32
    tall = jax.random.normal(k2, shape=(64, 32), dtype=jnp.float32)
    u_tall = newton_schulz_orthogonalize(tall, steps=5)
    assert u_tall.shape == (64, 32)
    gram_tall = u_tall.T @ u_tall
    err_tall = float(jnp.linalg.norm(gram_tall - jnp.eye(32)) / jnp.sqrt(32.0))
    assert err_tall < 0.25, f"Tall orthogonality normalized error too high: {err_tall:.4f}"


def test_shampoo_damped_inverse_fourth_root_identity():
    """Verifies ((M + eps I)^(-1/4))^4 @ (M + eps I) == I on ill-conditioned SPD input."""
    key = jax.random.PRNGKey(7)
    a = jax.random.normal(key, shape=(24, 24), dtype=jnp.float32)
    spd = a @ a.T
    eps = 1e-4

    inv_quarter = matrix_inv_fourth_root(spd, eps=eps)
    inv_full = inv_quarter @ inv_quarter @ inv_quarter @ inv_quarter
    reconstructed_eye = inv_full @ (spd + eps * jnp.eye(24, dtype=jnp.float32))
    assert jnp.allclose(reconstructed_eye, jnp.eye(24, dtype=jnp.float32), atol=1e-4)


def test_muon_and_shampoo_convergence_on_ill_conditioned_quadratic():
    """Verifies both optimizers strictly reduce loss on an ill-conditioned matrix objective."""
    m_dim, n_dim = 32, 24
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(42), 3)

    # Construct left/right ill-conditioned Hessians (condition number ~ 100 each -> 10^4 total)
    u_left, _ = jnp.linalg.qr(jax.random.normal(k1, (m_dim, m_dim)))
    u_right, _ = jnp.linalg.qr(jax.random.normal(k2, (n_dim, n_dim)))
    eig_left = jnp.geomspace(1.0, 100.0, m_dim)
    eig_right = jnp.geomspace(1.0, 100.0, n_dim)

    a_mat = (u_left * eig_left[None, :]) @ u_left.T
    b_mat = (u_right * eig_right[None, :]) @ u_right.T
    w_init = jax.random.normal(k3, (m_dim, n_dim), dtype=jnp.float32)

    def loss_fn(w):
        return 0.5 * jnp.sum((a_mat @ w @ b_mat) * w)

    grad_fn = jax.jit(jax.grad(loss_fn))
    init_loss = float(loss_fn(w_init))

    # Run Muon
    w_muon = w_init
    s_muon = init_muon(w_muon)
    for _ in range(150):
        w_muon, s_muon = step_muon(w_muon, grad_fn(w_muon), s_muon, lr=0.05)

    # Run Shampoo
    w_shampoo = w_init
    s_shampoo = init_shampoo(w_shampoo)
    for _ in range(150):
        w_shampoo, s_shampoo = step_shampoo(w_shampoo, grad_fn(w_shampoo), s_shampoo, lr=0.1)

    assert float(loss_fn(w_muon)) < init_loss * 1e-3
    assert float(loss_fn(w_shampoo)) < init_loss * 1e-5