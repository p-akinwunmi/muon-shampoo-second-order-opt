# AGENTS.md — muon-shampoo-second-order-opt

## Invariants
- Muon Newton-Schulz quintic iteration must operate strictly on 2D weight matrices (`[m, n]`) in `jnp.float32` accumulation and return updates whose singular values cluster near `1.0` (`||U^T U - I||_F` verified in tests).
- Shampoo left (`[m, m]`) and right (`[n, n]`) Kronecker preconditioners must add explicit Tikhonov damping (`epsilon * I`) prior to inverse fourth-root computation to guarantee SPD conditioning.
- All optimizer state transitions must be pure functional PyTree updates compatible with `jax.jit`.

## Commands
- Run tests: `.\.venv\Scripts\python.exe -m pytest -v`
- Run benchmark: `.\.venv\Scripts\python.exe benchmarks\bench_conditioning.py`