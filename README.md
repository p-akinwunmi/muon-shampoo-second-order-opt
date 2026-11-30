# muon-shampoo-second-order-opt

Matrix-aware second-order and orthogonalized optimizers implemented from scratch in pure, XLA-compilable JAX (`jax.jit`, `jax.lax.fori_loop`).

## Architecture
- **`src/second_order_opt/muon.py`**: Implements **Muon** (Momentum Orthogonalized by Newton-Schulz), applying Nesterov momentum followed by a 5-step quintic polynomial iteration ($X_{k+1} = a X_k + b (X_k X_k^T) X_k + c (X_k X_k^T)^2 X_k$) to approximate the nearest semi-orthogonal matrix $U V^T$ without SVD overhead.
- **`src/second_order_opt/shampoo.py`**: Implements **Shampoo** Kronecker-factored preconditioning, maintaining exponential moving averages of left ($L_t = \beta_2 L_{t-1} + (1 - \beta_2) G_t G_t^T$) and right ($R_t = \beta_2 R_{t-1} + (1 - \beta_2) G_t^T G_t$) gradient statistics and applying damped inverse fourth-root updates $(L_t + \epsilon I)^{-1/4} G_t (R_t + \epsilon I)^{-1/4}$.
- **`benchmarks/bench_conditioning.py`**: Compares convergence speed and condition-number sensitivity of AdamW, Muon, and Shampoo on an ill-conditioned matrix regression problem ($\kappa(H) \approx 10^4$).

## Quickstart & Verification
```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe benchmarks\bench_conditioning.py