"""Ejecuta de forma reproducible todos los experimentos del laboratorio."""

from __future__ import annotations

from contextlib import redirect_stdout
import sys
from typing import Callable

import matplotlib

# The GUI loads saved PNGs; Agg avoids creating Matplotlib windows in its worker thread.
matplotlib.use("Agg")

from src.proyecto_a import ejecutar_proyecto_a
from src.proyecto_b import ejecutar_proyecto_b
from src.proyecto_c import ejecutar_proyecto_c
from src.utils import (
    OUTPUT_DIR,
    crear_rng,
    mostrar_figuras,
    preparar_directorios,
    reporte_versiones,
)


class Tee:
    """Escribe simultáneamente en consola y archivo de resumen."""

    def __init__(self, *streams, on_write: Callable[[str], None] | None = None):
        self.streams = streams
        self.on_write = on_write

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        if self.on_write is not None:
            self.on_write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def ejecutar_pipeline(
    mostrar: bool = True,
    on_output: Callable[[str], None] | None = None,
) -> None:
    preparar_directorios()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_DIR / "resumen_ejecucion.txt"
    with log_path.open("w", encoding="utf-8") as log:
        with redirect_stdout(Tee(sys.stdout, log, on_write=on_output)):
            print("Laboratorio de confiabilidad de un servicio")
            print("Semilla: 701 | Repeticiones Monte Carlo: 20 000")
            reporte_versiones()
            rng = crear_rng(701)
            ejecutar_proyecto_a(rng=rng)
            ejecutar_proyecto_b(rng=rng)
            ejecutar_proyecto_c(rng=rng)
            if mostrar:
                mostrar_figuras()
            print(f"\nEjecución completada. Resumen guardado en {log_path}.")


def main() -> None:
    if "--cli" in sys.argv[1:]:
        ejecutar_pipeline(mostrar=True)
        return

    from src.gui import GUIUnavailableError, iniciar_interfaz

    try:
        iniciar_interfaz(ejecutar_pipeline)
    except GUIUnavailableError as error:
        print(f"{error}\nSe ejecutará el laboratorio en modo terminal.")
        ejecutar_pipeline(mostrar=True)


if __name__ == "__main__":
    main()
