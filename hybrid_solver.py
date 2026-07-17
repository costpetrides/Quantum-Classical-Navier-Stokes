"""Hybrid quantum–classical SIMPLE solver for incompressible Navier–Stokes.

The momentum equations are solved classically on a staggered finite-volume grid.
Pressure correction (Poisson solve) uses scipy.sparse.linalg.spsolve globally,
except for a central sub-block where a Variational Quantum Eigensolver (VQE)
refines the solution after a Schur-complement reduction of neighbor coupling.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.linalg import spsolve

from vqe_pressure import _classical_block_solution, _residual_norm, vqe_linear_solve


# ---------------------------------------------------------------------------
# SIMPLE building blocks (staggered grid, lid-driven cavity)
# ---------------------------------------------------------------------------

def u_momentum(imax, jmax, dx, dy, rho, mu, u, v, p, velocity, alpha):
    u_star = np.zeros((imax + 1, jmax))
    d_u = np.zeros((imax + 1, jmax))

    De = mu * dy / dx
    Dw = mu * dy / dx
    Dn = mu * dx / dy
    Ds = mu * dx / dy

    def A(F, D):
        return max(0.0, (1.0 - 0.1 * abs(F / D)) ** 5)

    for i in range(1, imax):
        for j in range(1, jmax - 1):
            Fe = 0.5 * rho * dy * (u[i + 1, j] + u[i, j])
            Fw = 0.5 * rho * dy * (u[i - 1, j] + u[i, j])
            Fn = 0.5 * rho * dx * (v[i, j + 1] + v[i - 1, j + 1])
            Fs = 0.5 * rho * dx * (v[i, j] + v[i - 1, j])

            aE = De * A(Fe, De) + max(-Fe, 0.0)
            aW = Dw * A(Fw, Dw) + max(Fw, 0.0)
            aN = Dn * A(Fn, Dn) + max(-Fn, 0.0)
            aS = Ds * A(Fs, Ds) + max(Fs, 0.0)
            aP = aE + aW + aN + aS + (Fe - Fw) + (Fn - Fs)

            pressure_term = (p[i - 1, j] - p[i, j]) * dy
            u_star[i, j] = (
                alpha / aP
                * (
                    aE * u[i + 1, j]
                    + aW * u[i - 1, j]
                    + aN * u[i, j + 1]
                    + aS * u[i, j - 1]
                    + pressure_term
                )
                + (1.0 - alpha) * u[i, j]
            )
            d_u[i, j] = alpha * dy / aP

    for i in range(1, imax):
        for j in (0, jmax - 1):
            Fe = 0.5 * rho * dy * (u[i + 1, j] + u[i, j])
            Fw = 0.5 * rho * dy * (u[i - 1, j] + u[i, j])
            if j == 0:
                Fn = 0.5 * rho * dx * (v[i, j + 1] + v[i - 1, j + 1])
                Fs = 0.0
                aN = Dn * A(Fn, Dn) + max(-Fn, 0.0)
                aS = 0.0
            else:
                Fn = 0.0
                Fs = 0.5 * rho * dx * (v[i, j] + v[i - 1, j])
                aN = 0.0
                aS = Ds * A(Fs, Ds) + max(Fs, 0.0)

            aE = De * A(Fe, De) + max(-Fe, 0.0)
            aW = Dw * A(Fw, Dw) + max(Fw, 0.0)
            aP = aE + aW + aN + aS + (Fe - Fw) + (Fn - Fs)
            d_u[i, j] = alpha * dy / aP

    u_star[0, :jmax] = -u_star[1, :jmax]
    u_star[imax, :jmax] = -u_star[imax - 1, :jmax]
    u_star[:, 0] = 0.0
    u_star[:, jmax - 1] = velocity
    return u_star, d_u


def v_momentum(imax, jmax, dx, dy, rho, mu, u, v, p, alpha):
    v_star = np.zeros((imax, jmax + 1))
    d_v = np.zeros((imax, jmax + 1))

    De = mu * dy / dx
    Dw = mu * dy / dx
    Dn = mu * dx / dy
    Ds = mu * dx / dy

    def A(F, D):
        return max(0.0, (1.0 - 0.1 * abs(F / D)) ** 5)

    for i in range(1, imax - 1):
        for j in range(1, jmax):
            Fe = 0.5 * rho * dy * (u[i + 1, j] + u[i + 1, j - 1])
            Fw = 0.5 * rho * dy * (u[i, j] + u[i, j - 1])
            Fn = 0.5 * rho * dx * (v[i, j] + v[i, j + 1])
            Fs = 0.5 * rho * dx * (v[i, j - 1] + v[i, j])

            aE = De * A(Fe, De) + max(-Fe, 0.0)
            aW = Dw * A(Fw, Dw) + max(Fw, 0.0)
            aN = Dn * A(Fn, Dn) + max(-Fn, 0.0)
            aS = Ds * A(Fs, Ds) + max(Fs, 0.0)
            aP = aE + aW + aN + aS + (Fe - Fw) + (Fn - Fs)

            pressure_term = (p[i, j - 1] - p[i, j]) * dx
            v_star[i, j] = (
                alpha / aP
                * (
                    aE * v[i + 1, j]
                    + aW * v[i - 1, j]
                    + aN * v[i, j + 1]
                    + aS * v[i, j - 1]
                    + pressure_term
                )
                + (1.0 - alpha) * v[i, j]
            )
            d_v[i, j] = alpha * dx / aP

    for j in range(1, jmax):
        for i in (0, imax - 1):
            if i == 0:
                Fe = 0.5 * rho * dy * (u[i + 1, j] + u[i + 1, j - 1])
                Fw = 0.0
                aE = De * A(Fe, De) + max(-Fe, 0.0)
                aW = 0.0
            else:
                Fe = 0.0
                Fw = 0.5 * rho * dy * (u[i, j] + u[i, j - 1])
                aE = 0.0
                aW = Dw * A(Fw, Dw) + max(Fw, 0.0)

            Fn = 0.5 * rho * dx * (v[i, j] + v[i, j + 1])
            Fs = 0.5 * rho * dx * (v[i, j - 1] + v[i, j])
            aN = Dn * A(Fn, Dn) + max(-Fn, 0.0)
            aS = Ds * A(Fs, Ds) + max(Fs, 0.0)
            aP = aE + aW + aN + aS + (Fe - Fw) + (Fn - Fs)
            d_v[i, j] = alpha * dx / aP

    v_star[0, :] = 0.0
    v_star[imax - 1, :] = 0.0
    v_star[:, 0] = -v_star[:, 1]
    v_star[:, jmax] = -v_star[:, jmax - 1]
    return v_star, d_v


def get_rhs(imax, jmax, dx, dy, rho, u_star, v_star):
    stride = jmax
    bp = np.zeros(imax * jmax)
    for j in range(jmax):
        for i in range(imax):
            pos = i + j * stride
            bp[pos] = rho * (
                u_star[i, j] * dy
                - u_star[i + 1, j] * dy
                + v_star[i, j] * dx
                - v_star[i, j + 1] * dx
            )
    bp[0] = 0.0
    return bp


def get_coeff_mat(imax, jmax, dx, dy, rho, d_u, d_v) -> csr_matrix:
    stride = jmax
    n = imax * jmax
    Ap = lil_matrix((n, n))

    for j in range(jmax):
        for i in range(imax):
            pos = i + j * stride
            if i == 0 and j == 0:
                Ap[pos, pos] = 1.0
                continue

            aE = aW = aN = aS = 0.0
            if i < imax - 1:
                aE = -rho * d_u[i + 1, j] * dy
                Ap[pos, pos + 1] = aE
            if i > 0:
                aW = -rho * d_u[i, j] * dy
                Ap[pos, pos - 1] = aW
            if j < jmax - 1:
                aN = -rho * d_v[i, j + 1] * dx
                Ap[pos, pos + stride] = aN
            if j > 0:
                aS = -rho * d_v[i, j] * dx
                Ap[pos, pos - stride] = aS

            Ap[pos, pos] = -(aE + aW + aN + aS)

    return Ap.tocsr()


def _flat_to_grid(imax, jmax, flat: np.ndarray) -> np.ndarray:
    grid = np.zeros((imax, jmax))
    z = 0
    for j in range(jmax):
        for i in range(imax):
            grid[i, j] = flat[z]
            z += 1
    return grid


def pressure_correct_classical(imax, jmax, rhsp, Ap, p, alpha):
    p_prime_interior = spsolve(Ap, rhsp)
    p_prime = _flat_to_grid(imax, jmax, p_prime_interior)
    pressure = p + alpha * p_prime
    pressure[0, 0] = 0.0
    return pressure, p_prime


def pressure_correct_hybrid(
    imax,
    jmax,
    rhsp,
    Ap,
    p,
    alpha,
    block_indices: np.ndarray,
    vqe_kwargs: dict[str, Any],
):
    """Hybrid pressure correction: classical global + VQE on central sub-block.

    Neighbor coupling to cells outside the quantum subregion is subtracted from
    the block RHS (Schur-style reduction) using a classical warm-start solution.
    """
    n = imax * jmax
    outside = np.setdiff1d(np.arange(n), block_indices)

    p_prime_classical = spsolve(Ap, rhsp)

    Ap_block = Ap[block_indices[:, None], block_indices].toarray()
    if outside.size:
        Ap_coupling = Ap[block_indices[:, None], outside].toarray()
        rhs_block = rhsp[block_indices] - Ap_coupling @ p_prime_classical[outside]
    else:
        rhs_block = rhsp[block_indices]

    p_block_classical = _classical_block_solution(Ap_block, rhs_block)
    p_block_vqe = vqe_linear_solve(Ap_block, rhs_block, **vqe_kwargs)

    res_classical = _residual_norm(Ap_block, p_block_classical, rhs_block)
    res_vqe = _residual_norm(Ap_block, p_block_vqe, rhs_block)

    # If VQE does not improve the block solve, keep the full classical field.
    if res_vqe <= res_classical * (1.0 + 1e-8):
        p_prime_total = p_prime_classical.copy()
        p_prime_total[block_indices] = p_block_vqe
    else:
        p_prime_total = p_prime_classical.copy()

    p_prime = _flat_to_grid(imax, jmax, p_prime_total)
    pressure = p + alpha * p_prime
    pressure[0, 0] = 0.0
    return pressure, p_prime


def update_velocity(imax, jmax, u_star, v_star, p_prime, d_u, d_v, velocity):
    u = np.zeros((imax + 1, jmax))
    v = np.zeros((imax, jmax + 1))

    for i in range(1, imax):
        for j in range(1, jmax - 1):
            u[i, j] = u_star[i, j] + d_u[i, j] * (p_prime[i - 1, j] - p_prime[i, j])

    for i in range(1, imax - 1):
        for j in range(1, jmax):
            v[i, j] = v_star[i, j] + d_v[i, j] * (p_prime[i, j - 1] - p_prime[i, j])

    v[0, :] = 0.0
    v[imax - 1, :] = 0.0
    v[:, 0] = -v[:, 1]
    v[:, -1] = -v[:, -2]

    u[0, :] = -u[1, :]
    u[imax, :] = -u[imax - 1, :]
    u[:, 0] = 0.0
    u[:, -1] = velocity
    return u, v


def check_divergence_free(imax, jmax, dx, dy, u, v):
    div = np.zeros((imax, jmax))
    for i in range(imax):
        for j in range(jmax):
            div[i, j] = (1.0 / dx) * (u[i, j] - u[i + 1, j]) + (1.0 / dy) * (
                v[i, j] - v[i, j + 1]
            )
    return div


def central_block_indices(imax: int, jmax: int, block_size: int) -> np.ndarray:
    """Linear indices of a centered block_size x block_size pressure subregion."""
    stride = jmax
    i0 = imax // 2 - block_size // 2
    j0 = jmax // 2 - block_size // 2
    indices = []
    for j in range(j0, j0 + block_size):
        for i in range(i0, i0 + block_size):
            indices.append(i + j * stride)
    return np.array(indices, dtype=int)


@dataclass
class SolverConfig:
    imax: int = 30
    jmax: int = 30
    max_iteration: int = 3000
    rho: float = 1.0
    velocity: float = 1.0
    reynolds: float = 10.0
    alpha_p: float = 0.1
    alpha_u: float = 0.7
    tol: float = 1e-5
    block_size: int = 3
    vqe_kwargs: dict[str, Any] = field(
        default_factory=lambda: {"n_layers": 2, "n_steps": 80, "stepsize": 0.08}
    )


def run_simple_solver(
    *,
    hybrid: bool = False,
    block_size: int = 3,
    vqe_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
    config: SolverConfig | None = None,
) -> dict[str, Any]:
    """Run the SIMPLE algorithm (classical or hybrid quantum–classical).

    Returns a dict with velocity fields, convergence history, and metadata.
    """
    cfg = config or SolverConfig()
    if vqe_kwargs is not None:
        cfg.vqe_kwargs = vqe_kwargs
    if block_size is not None:
        cfg.block_size = block_size

    imax, jmax = cfg.imax, cfg.jmax
    dx = 1.0 / (imax - 1)
    dy = 1.0 / (jmax - 1)
    mu = 1.0 / cfg.reynolds

    p = np.zeros((imax, jmax))
    p_star = np.zeros_like(p)
    u = np.zeros((imax + 1, jmax))
    v = np.zeros((imax, jmax + 1))
    u[:, jmax - 1] = cfg.velocity

    block_indices = None
    if hybrid:
        block_indices = central_block_indices(imax, jmax, cfg.block_size)

    res_hist: list[float] = []
    max_res = np.inf
    iteration = 0
    t_start = time.perf_counter()

    while iteration < cfg.max_iteration and max_res > cfg.tol:
        iteration += 1

        u_star, d_u = u_momentum(
            imax, jmax, dx, dy, cfg.rho, mu, u, v, p_star, cfg.velocity, cfg.alpha_u
        )
        v_star, d_v = v_momentum(
            imax, jmax, dx, dy, cfg.rho, mu, u, v, p_star, cfg.alpha_u
        )

        u_old = u.copy()
        v_old = v.copy()

        rhsp = get_rhs(imax, jmax, dx, dy, cfg.rho, u_star, v_star)
        Ap = get_coeff_mat(imax, jmax, dx, dy, cfg.rho, d_u, d_v)

        if hybrid:
            p, p_prime = pressure_correct_hybrid(
                imax,
                jmax,
                rhsp,
                Ap,
                p_star,
                cfg.alpha_p,
                block_indices,
                cfg.vqe_kwargs,
            )
        else:
            p, p_prime = pressure_correct_classical(
                imax, jmax, rhsp, Ap, p_star, cfg.alpha_p
            )

        u, v = update_velocity(
            imax, jmax, u_star, v_star, p_prime, d_u, d_v, cfg.velocity
        )
        p_star = p.copy()

        max_res = max(np.max(np.abs(u - u_old)), np.max(np.abs(v - v_old)))
        res_hist.append(max_res)

        if verbose and iteration % 50 == 0:
            mode = "hybrid" if hybrid else "classical"
            print(f"[{mode}] iter={iteration:4d}  residual={max_res:.3e}")

        if max_res > 5.0:
            if verbose:
                print("Diverging — stopping early.")
            break

    runtime = time.perf_counter() - t_start
    method = "Hybrid SIMPLE + VQE" if hybrid else "Classical SIMPLE"

    return {
        "method": method,
        "u": u,
        "v": v,
        "p": p,
        "res_hist": res_hist,
        "iterations": iteration,
        "residual": max_res,
        "runtime": runtime,
        "imax": imax,
        "jmax": jmax,
        "dx": dx,
        "dy": dy,
        "reynolds": cfg.reynolds,
        "hybrid": hybrid,
        "block_size": cfg.block_size if hybrid else None,
    }


if __name__ == "__main__":
    from results_analysis import save_all_results

    classical = run_simple_solver(hybrid=False, verbose=False)
    hybrid = run_simple_solver(hybrid=True, verbose=False)
    save_all_results(classical, hybrid, output_dir="results")
