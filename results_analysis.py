"""Publication-quality figures and CSV export for SIMPLE solver results."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Publication-style defaults (matplotlib only)
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def velocity_magnitude_field(result: dict[str, Any]) -> np.ndarray:
    """Cell-centre velocity magnitude from staggered u, v."""
    imax, jmax = result["imax"], result["jmax"]
    u, v = result["u"], result["v"]
    u_c = 0.5 * (u[0:imax, :] + u[1 : imax + 1, :])
    v_c = 0.5 * (v[:, 0:jmax] + v[:, 1 : jmax + 1])
    return np.sqrt(u_c**2 + v_c**2)


def pressure_mesh(result: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pressure cell-centre coordinates and field."""
    imax, jmax = result["imax"], result["jmax"]
    dx, dy = result["dx"], result["dy"]
    x = np.linspace(dx / 2, 1.0 - dx / 2, imax)
    y = np.linspace(dy / 2, 1.0 - dy / 2, jmax)
    X, Y = np.meshgrid(x, y, indexing="ij")
    return X, Y, result["p"]


def _l2_error(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    norm_b = np.linalg.norm(b.ravel())
    if norm_b < 1e-15:
        return float(np.linalg.norm(diff.ravel()))
    return float(np.linalg.norm(diff.ravel()) / norm_b)


def compute_comparison_metrics(
    classical: dict[str, Any], hybrid: dict[str, Any]
) -> dict[str, float]:
    p_c = classical["p"]
    p_h = hybrid["p"]
    p_diff = p_h - p_c

    v_c = velocity_magnitude_field(classical)
    v_h = velocity_magnitude_field(hybrid)

    return {
        "relative_error_vs_classical": _l2_error(v_h, v_c),
        "max_pressure_difference": float(np.max(np.abs(p_diff))),
        "mean_pressure_difference": float(np.mean(np.abs(p_diff))),
        "l2_pressure_error": float(np.linalg.norm(p_diff.ravel())),
    }


def _contour_panel(ax, X, Y, field, title, cmap="viridis", vmin=None, vmax=None):
    cf = ax.contourf(X, Y, field.T, levels=32, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_aspect("equal")
    return cf


def save_convergence_figure(
    classical: dict[str, Any],
    hybrid: dict[str, Any],
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    iterations_c = np.arange(1, len(classical["res_hist"]) + 1)
    iterations_h = np.arange(1, len(hybrid["res_hist"]) + 1)

    ax.semilogy(iterations_c, classical["res_hist"], "o-", ms=3, lw=1.5, label="Classical SIMPLE")
    ax.semilogy(iterations_h, hybrid["res_hist"], "s-", ms=3, lw=1.5, label="Hybrid SIMPLE + VQE")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Velocity residual")
    ax.set_title("SIMPLE convergence")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_pressure_comparison_figure(
    classical: dict[str, Any],
    hybrid: dict[str, Any],
    path: Path,
) -> None:
    Xc, Yc, p_c = pressure_mesh(classical)
    _, _, p_h = pressure_mesh(hybrid)
    p_diff = p_h - p_c

    vmin = min(p_c.min(), p_h.min())
    vmax = max(p_c.max(), p_h.max())
    dmax = np.max(np.abs(p_diff))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    cf0 = _contour_panel(axes[0], Xc, Yc, p_c, "Classical pressure", vmin=vmin, vmax=vmax)
    cf1 = _contour_panel(axes[1], Xc, Yc, p_h, "Hybrid pressure", vmin=vmin, vmax=vmax)
    cf2 = _contour_panel(
        axes[2], Xc, Yc, p_diff, "Difference (Hybrid $-$ Classical)", cmap="RdBu_r", vmin=-dmax, vmax=dmax
    )

    fig.colorbar(cf0, ax=axes[0], fraction=0.046)
    fig.colorbar(cf1, ax=axes[1], fraction=0.046)
    fig.colorbar(cf2, ax=axes[2], fraction=0.046)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_velocity_magnitude_figure(
    classical: dict[str, Any],
    hybrid: dict[str, Any],
    path: Path,
) -> None:
    Xc, Yc, _ = pressure_mesh(classical)
    v_c = velocity_magnitude_field(classical)
    v_h = velocity_magnitude_field(hybrid)
    v_diff = v_h - v_c

    vmin = min(v_c.min(), v_h.min())
    vmax = max(v_c.max(), v_h.max())
    dmax = np.max(np.abs(v_diff))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    cf0 = _contour_panel(axes[0], Xc, Yc, v_c, "Classical $|u|$", vmin=vmin, vmax=vmax)
    cf1 = _contour_panel(axes[1], Xc, Yc, v_h, "Hybrid $|u|$", vmin=vmin, vmax=vmax)
    cf2 = _contour_panel(
        axes[2],
        Xc,
        Yc,
        v_diff,
        "Difference (Hybrid $-$ Classical)",
        cmap="RdBu_r",
        vmin=-dmax,
        vmax=dmax,
    )

    fig.colorbar(cf0, ax=axes[0], fraction=0.046)
    fig.colorbar(cf1, ax=axes[1], fraction=0.046)
    fig.colorbar(cf2, ax=axes[2], fraction=0.046)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def build_summary_rows(
    classical: dict[str, Any],
    hybrid: dict[str, Any],
    metrics: dict[str, float],
) -> list[dict[str, Any]]:
    zero_metrics = {
        "relative_error_vs_classical": 0.0,
        "max_pressure_difference": 0.0,
        "mean_pressure_difference": 0.0,
        "l2_pressure_error": 0.0,
    }
    return [
        {
            "Method": classical["method"],
            "Iterations": classical["iterations"],
            "Final residual": classical["residual"],
            "Runtime (seconds)": classical["runtime"],
            **zero_metrics,
        },
        {
            "Method": hybrid["method"],
            "Iterations": hybrid["iterations"],
            "Final residual": hybrid["residual"],
            "Runtime (seconds)": hybrid["runtime"],
            **metrics,
        },
    ]


def save_summary_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "Method",
        "Iterations",
        "Final residual",
        "Runtime (seconds)",
        "Relative error vs classical",
        "Maximum pressure difference",
        "Mean pressure difference",
        "L2 pressure error",
    ]
    key_map = {
        "Relative error vs classical": "relative_error_vs_classical",
        "Maximum pressure difference": "max_pressure_difference",
        "Mean pressure difference": "mean_pressure_difference",
        "L2 pressure error": "l2_pressure_error",
    }

    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = {
                "Method": row["Method"],
                "Iterations": row["Iterations"],
                "Final residual": f"{row['Final residual']:.6e}",
                "Runtime (seconds)": f"{row['Runtime (seconds)']:.3f}",
            }
            for header, key in key_map.items():
                out[header] = f"{row[key]:.6e}"
            writer.writerow(out)


def print_execution_summary(
    classical: dict[str, Any],
    hybrid: dict[str, Any],
    metrics: dict[str, float],
    output_dir: Path,
) -> None:
    bar = "=" * 30
    print(bar)
    print("Classical SIMPLE")
    print(f"Iterations: {classical['iterations']}")
    print(f"Residual:   {classical['residual']:.3e}")
    print(f"Runtime:    {classical['runtime']:.2f} s")
    print()
    print("Hybrid SIMPLE + VQE")
    print(f"Iterations: {hybrid['iterations']}")
    print(f"Residual:   {hybrid['residual']:.3e}")
    print(f"Runtime:    {hybrid['runtime']:.2f} s")
    print()
    print(f"Pressure L2 error:  {metrics['l2_pressure_error']:.3e}")
    print(f"Max pressure error: {metrics['max_pressure_difference']:.3e}")
    print()
    print("Figures saved in:")
    print(f"  {output_dir.resolve()}/")
    print(bar)


def save_all_results(
    classical: dict[str, Any],
    hybrid: dict[str, Any],
    output_dir: str | Path = "results",
) -> dict[str, float]:
    """Generate figures, CSV, and return hybrid-vs-classical metrics."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics = compute_comparison_metrics(classical, hybrid)

    save_convergence_figure(classical, hybrid, out / "convergence_residual.png")
    save_pressure_comparison_figure(classical, hybrid, out / "pressure_comparison.png")
    save_velocity_magnitude_figure(classical, hybrid, out / "velocity_magnitude.png")

    rows = build_summary_rows(classical, hybrid, metrics)
    save_summary_csv(rows, out / "summary.csv")

    print_execution_summary(classical, hybrid, metrics, out)
    return metrics
