"""Variational Quantum Eigensolver (VQE) pressure-correction helper.

Solves a small linear system  A x = b  by minimizing the residual energy
    E(x) = ||A x - b||^2

Encoding (per component i):
    x_i = scale_i * <Z_i>
where scale_i is fixed from the classical block solution and <Z_i> comes from
a layered RY + CNOT ansatz.  Weights are warm-started so that <Z_i> matches
the classical solution at iteration zero, giving a stable hybrid coupling.
"""

from __future__ import annotations

import numpy as np

try:
    import pennylane as qml
    from pennylane import numpy as pnp

    _HAS_PENNYLANE = True
except ImportError:  # pragma: no cover
    _HAS_PENNYLANE = False


def _require_pennylane() -> None:
    if not _HAS_PENNYLANE:
        raise ImportError(
            "PennyLane is required for the hybrid VQE pressure solver. "
            "Install with: pip install pennylane"
        )


def _classical_block_solution(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


def _warm_start_angles(x: np.ndarray) -> np.ndarray:
    """RY angles such that <Z> = cos(theta) ~= sign(x) for |x| > 0."""
    signs = np.sign(x)
    signs[signs == 0.0] = 1.0
    # RY(theta)|0>: <Z> = cos(theta).  Choose theta = arccos(sign) -> 0 or pi.
    return np.where(signs > 0, 0.0, np.pi)


def vqe_linear_solve(
    A: np.ndarray,
    b: np.ndarray,
    *,
    n_layers: int = 2,
    n_steps: int = 80,
    stepsize: float = 0.08,
    seed: int = 0,
) -> np.ndarray:
    """Solve Ax = b on a small sub-block with VQE.

    Parameters
    ----------
    A : (n, n) ndarray
        Sub-block of the pressure-correction matrix.
    b : (n,) ndarray
        Reduced right-hand side (neighbor coupling already subtracted).
    n_layers : int
        Number of variational layers in the ansatz.
    n_steps : int
        Gradient-descent iterations (0 returns classical warm start).
    stepsize : float
        Optimizer learning rate.
    seed : int
        RNG seed for optional weight perturbation.

    Returns
    -------
    x : (n,) ndarray
        Approximate solution in physical units.
    """
    _require_pennylane()

    A_np = np.asarray(A, dtype=float)
    b_np = np.asarray(b, dtype=float).ravel()
    n = b_np.size
    if A_np.shape != (n, n):
        raise ValueError(f"A must be ({n}, {n}), got {A_np.shape}")

    x_classical = _classical_block_solution(A_np, b_np)
    scales = np.maximum(np.abs(x_classical), 1e-12)

    if n_steps <= 0:
        return x_classical

    A_q = pnp.array(A_np, dtype=float)
    b_q = pnp.array(b_np, dtype=float)
    scales_q = pnp.array(scales, dtype=float)

    base_angles = _warm_start_angles(x_classical)
    rng = np.random.default_rng(seed)
    n_params = n_layers * n
    init = np.tile(base_angles, n_layers)
    init += rng.normal(0.0, 0.02, size=n_params)

    weights = pnp.array(init, requires_grad=True)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def ansatz(w: pnp.ndarray) -> list:
        for layer in range(n_layers):
            offset = layer * n
            for wire in range(n):
                qml.RY(w[offset + wire], wires=wire)
            for wire in range(n - 1):
                qml.CNOT(wires=[wire, wire + 1])
        return [qml.expval(qml.PauliZ(wire)) for wire in range(n)]

    def predict(w: pnp.ndarray) -> pnp.ndarray:
        z = pnp.stack(ansatz(w))
        return scales_q * z

    def cost(w: pnp.ndarray) -> pnp.ndarray:
        x = predict(w)
        residual = A_q @ x - b_q
        return pnp.dot(residual, residual)

    opt = qml.AdamOptimizer(stepsize=stepsize)
    w = weights
    for _ in range(n_steps):
        w, _ = opt.step_and_cost(cost, w)

    return np.array(predict(w), dtype=float)


def vqe_linear_solve_with_fallback(
    A: np.ndarray,
    b: np.ndarray,
    **kwargs,
) -> tuple[np.ndarray, str]:
    """VQE solve with automatic fallback to classical direct solve."""
    if not _HAS_PENNYLANE:
        return _classical_block_solution(A, b), "classical (pennylane missing)"

    try:
        return vqe_linear_solve(A, b, **kwargs), "vqe"
    except Exception:
        return _classical_block_solution(A, b), "classical (vqe failed)"
