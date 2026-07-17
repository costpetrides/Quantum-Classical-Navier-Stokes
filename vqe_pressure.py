"""Variational Quantum Eigensolver (VQE) pressure-correction helper.

Solves a small linear system  A x = b  by minimizing the residual energy
    E(x) = ||A x - b||^2

Encoding (per component i):
    x_i = scale_i * <Z_i>,   <Z_i> = cos(theta_i) from RY gates

The ansatz is warm-started from the classical block solution and only
accepted when it does not increase the block residual (stable hybrid coupling).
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


def _residual_norm(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> float:
    r = A @ x - b
    return float(np.dot(r, r))


def _warm_start_angles(x_classical: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """RY angles with <Z_i> = x_i / scale_i at initialisation."""
    z_target = np.clip(x_classical / scales, -1.0, 1.0)
    return np.arccos(z_target)


def vqe_linear_solve(
    A: np.ndarray,
    b: np.ndarray,
    *,
    n_layers: int = 2,
    n_steps: int = 80,
    stepsize: float = 0.08,
    seed: int = 0,
    accept_tolerance: float = 1e-10,
) -> np.ndarray:
    """Solve Ax = b on a small sub-block with VQE.

    Returns the classical block solution when ``n_steps <= 0``, when PennyLane
    is unavailable, or when optimisation fails to improve the block residual.
    """
    A_np = np.asarray(A, dtype=float)
    b_np = np.asarray(b, dtype=float).ravel()
    n = b_np.size
    if A_np.shape != (n, n):
        raise ValueError(f"A must be ({n}, {n}), got {A_np.shape}")

    x_classical = _classical_block_solution(A_np, b_np)
    if n_steps <= 0 or not _HAS_PENNYLANE:
        return x_classical

    _require_pennylane()

    scales = np.maximum(np.abs(x_classical), 1e-12)
    classical_cost = _residual_norm(A_np, x_classical, b_np)
    best_x = x_classical.copy()
    best_cost = classical_cost

    A_q = pnp.array(A_np, dtype=float)
    b_q = pnp.array(b_np, dtype=float)
    scales_q = pnp.array(scales, dtype=float)

    base_angles = _warm_start_angles(x_classical, scales)
    init = np.tile(base_angles, n_layers)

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
        w, step_cost = opt.step_and_cost(cost, w)
        x_step = np.array(predict(w), dtype=float)
        cost_val = float(step_cost)
        if cost_val < best_cost * (1.0 - accept_tolerance):
            best_cost = cost_val
            best_x = x_step

    if _residual_norm(A_np, best_x, b_np) > classical_cost * (1.0 + accept_tolerance):
        return x_classical

    return best_x


def vqe_linear_solve_with_fallback(
    A: np.ndarray,
    b: np.ndarray,
    **kwargs,
) -> tuple[np.ndarray, str]:
    """VQE solve with automatic fallback to classical direct solve."""
    x_classical = _classical_block_solution(A, b)
    if not _HAS_PENNYLANE:
        return x_classical, "classical (pennylane missing)"

    try:
        x_vqe = vqe_linear_solve(A, b, **kwargs)
        if np.allclose(x_vqe, x_classical, rtol=0.0, atol=1e-12):
            return x_vqe, "classical (vqe not improved)"
        return x_vqe, "vqe"
    except Exception:
        return x_classical, "classical (vqe failed)"
