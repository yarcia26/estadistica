"""Proyecto B: pivotes exactos normales y diferencia de medias."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2, f, norm, t

from .utils import (
    B_REPETICIONES,
    crear_rng,
    error_estandar_mc,
    guardar_figura,
    guardar_tabla,
    imprimir_tabla,
    preparar_directorios,
)


def ejecutar_proyecto_b(
    B: int = B_REPETICIONES, rng: np.random.Generator | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if B < 2:
        raise ValueError("B debe ser al menos 2.")
    rng = rng or crear_rng()
    preparar_directorios()
    n_a, mu_a, sigma_a = 10, 100.0, 20.0
    n_b, mu_b, sigma_b = 15, 104.0, 15.0
    draws_a = rng.normal(mu_a, sigma_a, size=(B, n_a))
    draws_b = rng.normal(mu_b, sigma_b, size=(B, n_b))
    means_a = draws_a.mean(axis=1)
    means_b = draws_b.mean(axis=1)
    vars_a = draws_a.var(axis=1, ddof=1)
    vars_b = draws_b.var(axis=1, ddof=1)
    q = (n_a - 1) * vars_a / sigma_a**2
    statistic_t = (means_a - mu_a) / (np.sqrt(vars_a) / np.sqrt(n_a))
    statistic_f = (vars_a / sigma_a**2) / (vars_b / sigma_b**2)
    difference = means_a - means_b
    corr = float(np.corrcoef(means_a, vars_a)[0, 1])

    distributions = [
        ("Q", q, chi2(df=n_a - 1), chi2.ppf(0.95, df=n_a - 1)),
        ("T", statistic_t, t(df=n_a - 1), t.ppf(0.95, df=n_a - 1)),
        ("F", statistic_f, f(dfn=n_a - 1, dfd=n_b - 1),
         f.ppf(0.95, dfn=n_a - 1, dfd=n_b - 1)),
    ]
    pivot_rows: list[dict[str, float | str | int]] = []
    for name, values, distribution, theoretical_q95 in distributions:
        pivot_rows.append({
            "Pivote": name,
            "cuantil_0.95_simulado": float(np.quantile(values, 0.95)),
            "cuantil_0.95_teorico": float(theoretical_q95),
            "media_simulada": float(np.mean(values)),
            "media_teorica": float(distribution.mean()),
        })
    variance_d = sigma_a**2 / n_a + sigma_b**2 / n_b
    theoretical_p = float(norm.sf(0, loc=mu_a - mu_b, scale=np.sqrt(variance_d)))
    simulated_p = float(np.mean(difference > 0))
    difference_rows = pd.DataFrame([{
        "media_D_teorica": mu_a - mu_b,
        "varianza_D_teorica": variance_d,
        "correlacion_media_varianza_A": corr,
        "P_D_mayor_0_simulada": simulated_p,
        "EE_MC": error_estandar_mc(simulated_p, B),
        "P_D_mayor_0_teorica": theoretical_p,
        "B": B,
    }])
    pivots = pd.DataFrame(pivot_rows)
    guardar_tabla(pivots, "pb_pivotes")
    guardar_tabla(difference_rows, "pb_diferencia")
    imprimir_tabla("Proyecto B: cuantiles de pivotes", pivots)
    imprimir_tabla("Proyecto B: diferencia de medias y ortogonalidad", difference_rows)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (name, values, distribution, _) in zip(axes.flat[:3], distributions):
        sns.histplot(values, stat="density", bins=60, element="step", fill=False, ax=ax)
        grid = np.linspace(max(distribution.ppf(0.001), np.min(values)),
                           min(distribution.ppf(0.999), np.max(values)), 500)
        ax.plot(grid, distribution.pdf(grid), color="black", lw=1.8,
                label=f"{name} teórica")
        ax.set_title(f"Pivote {name}")
        ax.legend()
    sns.histplot(difference, stat="density", bins=60, element="step",
                 fill=False, ax=axes[1, 1], label="Monte Carlo")
    x = np.linspace(difference.min(), difference.max(), 500)
    axes[1, 1].plot(x, norm.pdf(x, loc=-4, scale=np.sqrt(55)), color="black",
                    lw=1.8, label="N(-4, 55)")
    axes[1, 1].set_title("Diferencia de medias D")
    axes[1, 1].legend()
    fig.tight_layout()
    guardar_figura(fig, "pb_pivotes_y_diferencia.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(x=means_a, y=vars_a, s=12, alpha=0.35, ax=ax)
    ax.set(title=f"Media y varianza muestral de A (correlación={corr:.4f})",
           xlabel="$\\bar{Y}_A$", ylabel="$S_A^2$")
    fig.tight_layout()
    guardar_figura(fig, "pb_correlacion_media_var.png")
    return pivots, difference_rows


if __name__ == "__main__":
    from .utils import mostrar_figuras

    ejecutar_proyecto_b()
    mostrar_figuras()
