"""Proyecto C: aproximación normal a la binomial y diseño de muestra."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binom, norm

from .utils import (
    B_REPETICIONES,
    crear_rng,
    error_estandar_mc,
    guardar_figura,
    guardar_tabla,
    imprimir_tabla,
    preparar_directorios,
)


def ejecutar_proyecto_c(
    B: int = B_REPETICIONES, rng: np.random.Generator | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if B < 2:
        raise ValueError("B debe ser al menos 2.")
    rng = rng or crear_rng()
    preparar_directorios()
    ps, ns = (0.02, 0.10, 0.50), (25, 100, 500)
    rows: list[dict[str, float | int | bool]] = []
    for p in ps:
        q = 1 - p
        for n in ns:
            mean = n * p
            sd = np.sqrt(n * p * q)
            k = math.ceil(mean + sd)
            exact = float(binom.sf(k - 1, n, p))
            normal_uncorrected = float(norm.sf((k - mean) / sd))
            normal_corrected = float(norm.sf((k - 0.5 - mean) / sd))
            simulated = float(np.mean(rng.binomial(n, p, size=B) >= k))
            rows.append({
                "p": p, "n": n, "k": k, "np": mean, "npq": n * p * q,
                "binomial_exacta": exact,
                "normal_sin_correccion": normal_uncorrected,
                "normal_con_correccion": normal_corrected,
                "simulacion_MC": simulated,
                "EE_MC": error_estandar_mc(simulated, B),
                "error_abs_sin_correccion": abs(normal_uncorrected - exact),
                "error_abs_con_correccion": abs(normal_corrected - exact),
                "criterio_Wackerly": bool(n > 9 * max(p, q) / min(p, q)),
            })
    approximations = pd.DataFrame(rows)
    guardar_tabla(approximations, "pc_aproximacion_binomial")
    imprimir_tabla("Proyecto C: colas binomiales", approximations)

    z = float(norm.ppf(0.975))
    sigma, tolerance = 20.0, 4.0
    n_min = math.ceil((z * sigma / tolerance) ** 2)
    design_rows: list[dict[str, float | int]] = []
    for n in (n_min - 1, n_min):
        draws = rng.normal(100.0, sigma, size=(B, n))
        estimate = float(np.mean(np.abs(draws.mean(axis=1) - 100.0) <= tolerance))
        design_rows.append({
            "n": n,
            "probabilidad_simulada": estimate,
            "EE_MC": error_estandar_mc(estimate, B),
            "probabilidad_teorica": float(
                norm.cdf(tolerance * np.sqrt(n) / sigma)
                - norm.cdf(-tolerance * np.sqrt(n) / sigma)
            ),
            "cumple_0.95_simulacion": int(estimate >= 0.95),
        })
    design = pd.DataFrame(design_rows)
    print(f"\nDiseño de muestra: z_0.975={z:.8f}, n mínimo calculado={n_min}.")
    imprimir_tabla("Validación Monte Carlo del diseño (n=96 vs n=97)", design)
    guardar_tabla(design, "pc_diseno_muestral")

    fig, ax = plt.subplots(figsize=(8, 5))
    for p in ps:
        group = approximations[approximations["p"] == p]
        ax.plot(group["n"], group["error_abs_con_correccion"], marker="o",
                label=f"p={p:g}, con corrección")
        ax.plot(group["n"], group["error_abs_sin_correccion"], marker="x",
                linestyle="--", label=f"p={p:g}, sin corrección")
    ax.set(xlabel="Tamaño muestral n", ylabel="Error absoluto vs. binomial exacta",
           title="Error de la aproximación normal en la cola")
    ax.set_yscale("log")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    guardar_figura(fig, "pc_errores_binomial.png")
    return approximations, design


if __name__ == "__main__":
    from .utils import mostrar_figuras

    ejecutar_proyecto_c()
    mostrar_figuras()
