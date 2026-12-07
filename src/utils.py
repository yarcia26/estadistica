"""Utilidades compartidas para reproducibilidad y exportación."""

from __future__ import annotations

import platform
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

SEED = 701
B_REPETICIONES = 20_000
RNG = np.random.default_rng(SEED)
OUTPUT_DIR = Path("outputs")
TABLE_DIR = OUTPUT_DIR / "tablas"
FIGURE_DIR = OUTPUT_DIR / "figuras"


def crear_rng(seed: int = SEED) -> np.random.Generator:
    """Crea un generador independiente y reproducible."""
    return np.random.default_rng(seed)


def preparar_directorios() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def reporte_versiones() -> dict[str, str]:
    """Devuelve e imprime versiones del entorno computacional."""
    versions = {
        "Python": platform.python_version(),
        "NumPy": np.__version__,
        "SciPy": scipy.__version__,
        "Pandas": pd.__version__,
    }
    print("Versiones del entorno:")
    for package, version in versions.items():
        print(f"  {package}: {version}")
    return versions


def error_estandar_mc(r_hat: float, B: int) -> float:
    """Error estándar Monte Carlo de una proporción estimada."""
    if B <= 0:
        raise ValueError("B debe ser un entero positivo.")
    if not 0 <= r_hat <= 1:
        raise ValueError("r_hat debe pertenecer al intervalo [0, 1].")
    if r_hat in (0, 1):
        warnings.warn(
            "La proporción simulada es 0 o 1; EE_MC = 0 es una estimación "
            "degenerada y no implica ausencia de incertidumbre Monte Carlo.",
            RuntimeWarning,
            stacklevel=2,
        )
    return float(np.sqrt(r_hat * (1 - r_hat) / B))


def guardar_tabla(df: pd.DataFrame, nombre: str) -> None:
    """Exporta una tabla a CSV y a Markdown sin dependencias opcionales."""
    preparar_directorios()
    df.to_csv(TABLE_DIR / f"{nombre}.csv", index=False, float_format="%.8g")
    headers = [str(column) for column in df.columns]
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in df.itertuples(index=False, name=None):
        cells = [
            f"{value:.6g}" if isinstance(value, (float, np.floating))
            else str(value)
            for value in row
        ]
        lines.append("| " + " | ".join(cells) + " |")
    markdown = "\n".join(lines)
    (TABLE_DIR / f"{nombre}.md").write_text(markdown + "\n", encoding="utf-8")


def imprimir_tabla(titulo: str, df: pd.DataFrame) -> None:
    print(f"\n{titulo}")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.6g}"))


def guardar_figura(fig: Any, nombre: str) -> None:
    preparar_directorios()
    fig.savefig(FIGURE_DIR / nombre, dpi=300, bbox_inches="tight")


def mostrar_figuras() -> None:
    """Muestra las figuras en pantalla cuando el backend admite ventanas."""
    backend = matplotlib.get_backend().lower()
    non_interactive = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}
    if backend in non_interactive:
        print(
            f"\nEl backend gráfico '{backend}' no admite ventanas. "
            f"Las figuras están guardadas en {FIGURE_DIR.resolve()}."
        )
    else:
        print("\nMostrando las figuras. Cierra las ventanas para finalizar.")
        plt.show()
    plt.close("all")
