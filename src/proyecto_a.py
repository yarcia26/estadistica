"""Proyecto A: distribuciones muestrales y Teorema del Límite Central."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gamma, norm

from .utils import (
    B_REPETICIONES,
    crear_rng,
    error_estandar_mc,
    guardar_figura,
    guardar_tabla,
    imprimir_tabla,
    preparar_directorios,
)

MU = 100.0
SIGMA_NORMAL = 20.0
SIGMA_EXPONENCIAL = 100.0
TAMANOS = (5, 25, 100)


def ejecutar_proyecto_a(
    B: int = B_REPETICIONES, rng: np.random.Generator | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simula poblaciones normal y exponencial y genera productos del Proyecto A."""
    if B < 2:
        raise ValueError("B debe ser al menos 2 para estimar la variabilidad.")
    rng = rng or crear_rng()
    preparar_directorios()
    filas_resumen: list[dict[str, float | int | str]] = []
    muestras: dict[tuple[str, int], np.ndarray] = {}

    for n in TAMANOS:
        normal_samples = rng.normal(MU, SIGMA_NORMAL, size=(B, n))
        exponential_samples = rng.exponential(SIGMA_EXPONENCIAL, size=(B, n))
        for nombre, draws, sigma in (
            ("Normal", normal_samples, SIGMA_NORMAL),
            ("Exponencial", exponential_samples, SIGMA_EXPONENCIAL),
        ):
            means = draws.mean(axis=1)
            standardized = (means - MU) / (sigma / np.sqrt(n))
            muestras[(nombre, n)] = standardized
            tail_hat = float(np.mean(standardized > 2))
            tail_mc = error_estandar_mc(tail_hat, B)
            tail_normal = float(norm.sf(2))
            tail_gamma = (
                float(gamma.sf(MU * n + 2 * SIGMA_EXPONENCIAL * np.sqrt(n),
                                a=n, scale=SIGMA_EXPONENCIAL))
                if nombre == "Exponencial"
                else np.nan
            )
            filas_resumen.append({
                "Poblacion": nombre,
                "n": n,
                "B": B,
                "media_empirica": float(np.mean(means)),
                "media_teorica": MU,
                "ee_empirico": float(np.std(means, ddof=1)),
                "ee_teorico": sigma / np.sqrt(n),
                "P_U_mayor_2_simulada": tail_hat,
                "EE_MC": tail_mc,
                "P_U_mayor_2_normal": tail_normal,
                "P_U_mayor_2_gamma_exacta": tail_gamma,
            })

    summary = pd.DataFrame(filas_resumen)
    guardar_tabla(summary, "pa_resumen")
    imprimir_tabla("Proyecto A: medias, errores estándar y cola", summary)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    population_grid = np.linspace(-10, 450, 700)
    sns.lineplot(
        x=population_grid, y=norm.pdf(population_grid, MU, SIGMA_NORMAL),
        ax=axes[0], label="Normal(100, 20²)", color="tab:blue",
    )
    exp_grid = np.linspace(0, 700, 700)
    sns.lineplot(
        x=exp_grid, y=gamma.pdf(exp_grid, a=1, scale=SIGMA_EXPONENCIAL),
        ax=axes[1], label="Exponencial(media=100)", color="tab:orange",
    )
    axes[0].set(title="Población Normal", xlabel="Latencia Y", ylabel="Densidad")
    axes[1].set(title="Población Exponencial", xlabel="Latencia Y", ylabel="Densidad")
    fig.suptitle("Poblaciones sintéticas del Proyecto A")
    fig.tight_layout()
    guardar_figura(fig, "pa_poblaciones.png")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey="row")
    x_grid = np.linspace(-4.5, 8.0, 700)
    for row, name in enumerate(("Normal", "Exponencial")):
        for col, n in enumerate(TAMANOS):
            ax = axes[row, col]
            sns.histplot(
                muestras[(name, n)], bins=55, stat="density", element="step",
                fill=False, ax=ax, label="Monte Carlo",
            )
            ax.plot(x_grid, norm.pdf(x_grid), color="black", lw=1.8, label="N(0,1)")
            if name == "Exponencial":
                sum_values = MU * n + SIGMA_EXPONENCIAL * np.sqrt(n) * x_grid
                density = gamma.pdf(
                    sum_values, a=n, scale=SIGMA_EXPONENCIAL
                ) * SIGMA_EXPONENCIAL * np.sqrt(n)
                ax.plot(x_grid, density, color="tab:red", lw=1.6,
                        linestyle="--", label="Gamma exacta estandarizada")
            ax.set(title=f"{name}, n={n}", xlabel="$U_n$", ylabel="Densidad")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
            elif row == 1 and col == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Convergencia de la distribución muestral estandarizada")
    fig.tight_layout()
    guardar_figura(fig, "pa_convergencia_tlc.png")
    return summary, pd.DataFrame()


if __name__ == "__main__":
    from .utils import mostrar_figuras

    ejecutar_proyecto_a()
    mostrar_figuras()
