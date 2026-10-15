# Quantum-Classical Navier-Stokes

A **hybrid quantum–classical solver** for the incompressible Navier–Stokes equations, integrating the **SIMPLE** algorithm with the **Variational Quantum Eigensolver (VQE)** for pressure correction within a computational fluid dynamics (CFD) framework! 

## Problem

Lid-driven cavity flow in a unit square at Reynolds number **Re = 10**:

- Top wall moves with velocity `U = 1`
- Remaining walls are stationary (no-slip)
- Incompressible, laminar flow

## Approach

| Step | Method |
|------|--------|
| Momentum (`u*`, `v*`) | Classical finite-volume SIMPLE (staggered grid) |
| Pressure correction (Poisson) | Classical `spsolve` globally |
| Central sub-block (`3×3`) | **VQE** (PennyLane) after Schur-complement RHS reduction |

The VQE encodes each pressure-correction component as `xᵢ = scale · ⟨Zᵢ⟩` from a layered RY + CNOT ansatz and minimizes `‖Ax − b‖²`.

## Files

| File | Description |
|------|-------------|
| `Classical.ipynb` | Standalone classical SIMPLE notebook |
| `Hybrid.ipynb` | Runs classical vs hybrid comparison and plots |
| `hybrid_solver.py` | SIMPLE loop + hybrid pressure correction |
| `vqe_pressure.py` | PennyLane VQE linear-system solver |
| `results_analysis.py` | Figures, CSV export, execution summary |
| `requirements.txt` | Python dependencies |

## Setup

On macOS, use `python3` and `pip3`:

```bash
python3 -m pip install -r requirements.txt
```

## Run

**From Python:**

```bash
python3 hybrid_solver.py
```

This runs classical and hybrid solvers, then writes publication figures and
`summary.csv` to the `results/` directory automatically.

**From notebook:**

Open `Hybrid.ipynb` in Jupyter or [Google Colab](https://colab.research.google.com/github/costpetrides/Quantum-Classical-Navier-Stokes/blob/main/Hybrid.ipynb).

## VQE parameters

In `Hybrid.ipynb` (or `run_simple_solver`):

```python
VQE_KWARGS = {
    "n_layers": 2,    # ansatz depth
    "n_steps": 80,    # optimizer iterations per pressure solve
    "stepsize": 0.12,   # learning rate
}
```

Increase `n_steps` for tighter VQE convergence (slower per SIMPLE iteration).

## References

- SIMPLE: Semi-Implicit Method for Pressure-Linked Equations
- VQE: variational minimization of a residual energy for linear systems
- PennyLane: https://pennylane.ai
