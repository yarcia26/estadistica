"""Interfaz gráfica Tkinter para ejecutar y explorar los resultados."""

from __future__ import annotations

import math
import queue
import threading
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Callable

import pandas as pd

from .utils import FIGURE_DIR, TABLE_DIR

Pipeline = Callable[..., None]


class GUIUnavailableError(RuntimeError):
    """Señala que Tk no puede crear una ventana en el entorno actual."""


PROJECTS = (
    (
        "Proyecto A",
        ("pa_resumen.csv",),
        ("pa_poblaciones.png", "pa_convergencia_tlc.png"),
    ),
    (
        "Proyecto B",
        ("pb_pivotes.csv", "pb_diferencia.csv"),
        ("pb_pivotes_y_diferencia.png", "pb_correlacion_media_var.png"),
    ),
    (
        "Proyecto C",
        ("pc_aproximacion_binomial.csv", "pc_diseno_muestral.csv"),
        ("pc_errores_binomial.png",),
    ),
)


class LaboratorioGUI:
    def __init__(self, root: tk.Tk, pipeline: Pipeline):
        self.root = root
        self.pipeline = pipeline
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.run_button: ttk.Button
        self.status: ttk.Label
        self.log: tk.Text
        self.result_pages: list[tuple[ttk.Frame, str, str]] = []
        self.root.title("Laboratorio de confiabilidad de un servicio")
        self.root.geometry("1180x820")
        self.root.minsize(820, 600)
        self._build()
        self.root.after(100, self._read_events)

    def _build(self) -> None:
        header = ttk.Frame(self.root, padding=(12, 10))
        header.pack(fill="x")
        ttk.Label(
            header,
            text="Laboratorio de confiabilidad de un servicio",
            font=("TkDefaultFont", 16, "bold"),
        ).pack(side="left")
        self.run_button = ttk.Button(
            header, text="Ejecutar laboratorio", command=self._start_pipeline
        )
        self.run_button.pack(side="right")

        self.status = ttk.Label(
            self.root, text="Listo para ejecutar.", padding=(12, 0, 12, 8)
        )
        self.status.pack(fill="x")

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self._build_home(notebook)
        for title, tables, figures in PROJECTS:
            self._build_project(notebook, title, tables, figures)

    def _build_home(self, notebook: ttk.Notebook) -> None:
        page = ttk.Frame(notebook, padding=12)
        notebook.add(page, text="Inicio y ejecución")
        ttk.Label(
            page,
            text=(
                "Ejecuta los tres proyectos con semilla 701 y 20 000 "
                "repeticiones Monte Carlo. Las pestañas de cada proyecto "
                "mostrarán sus tablas y figuras al terminar."
            ),
            wraplength=1050,
            justify="left",
        ).pack(anchor="w", pady=(0, 10))

        log_frame = ttk.LabelFrame(page, text="Registro de ejecución", padding=6)
        log_frame.pack(fill="both", expand=True)
        self.log = tk.Text(log_frame, wrap="none", height=24, state="disabled")
        y_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        x_scroll = ttk.Scrollbar(log_frame, orient="horizontal", command=self.log.xview)
        self.log.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        self.log.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)

    def _build_project(
        self,
        notebook: ttk.Notebook,
        title: str,
        tables: tuple[str, ...],
        figures: tuple[str, ...],
    ) -> None:
        page = ttk.Frame(notebook, padding=6)
        notebook.add(page, text=title)
        content = ttk.Notebook(page)
        content.pack(fill="both", expand=True)
        table_pages = []
        for table_name in tables:
            table_page = ttk.Frame(content, padding=5)
            content.add(table_page, text=table_name.removesuffix(".csv"))
            self.result_pages.append((table_page, "table", table_name))
            table_pages.append(table_page)
        for figure_name in figures:
            figure_page = ttk.Frame(content, padding=5)
            content.add(figure_page, text=figure_name.removesuffix(".png"))
            self.result_pages.append((figure_page, "figure", figure_name))
            self._show_placeholder(figure_page, "Ejecuta el laboratorio para ver la figura.")
        for table_page in table_pages:
            self._show_placeholder(table_page, "Ejecuta el laboratorio para ver la tabla.")

    @staticmethod
    def _show_placeholder(parent: ttk.Frame, text: str) -> None:
        ttk.Label(parent, text=text, padding=20).pack(anchor="center")

    def _start_pipeline(self) -> None:
        self.run_button.configure(state="disabled")
        self.status.configure(text="Ejecutando simulaciones...")
        self._append_log("\nIniciando ejecución...\n")
        worker = threading.Thread(target=self._run_pipeline, daemon=True)
        worker.start()

    def _run_pipeline(self) -> None:
        try:
            self.pipeline(
                mostrar=False,
                on_output=lambda text: self.events.put(("output", text)),
            )
        except Exception:
            self.events.put(("failure", traceback.format_exc()))
        else:
            self.events.put(("success", ""))

    def _read_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "output":
                    self._append_log(payload)
                elif kind == "success":
                    self._refresh_results()
                    self.status.configure(text="Ejecución completada. Tablas y figuras listas.")
                    self.run_button.configure(state="normal")
                elif kind == "failure":
                    self._append_log(payload)
                    self.status.configure(text="La ejecución terminó con errores.")
                    self.run_button.configure(state="normal")
                    messagebox.showerror(
                        "Error de ejecución",
                        "El laboratorio no pudo completarse. Revisa el registro para "
                        "ver el detalle del error.",
                        parent=self.root,
                    )
        except queue.Empty:
            pass
        self.root.after(100, self._read_events)

    def _append_log(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _refresh_results(self) -> None:
        for page, kind, filename in self.result_pages:
            for child in page.winfo_children():
                child.destroy()
            path = (TABLE_DIR if kind == "table" else FIGURE_DIR) / filename
            if not path.is_file():
                self._show_placeholder(page, f"No se encontró el archivo: {path}")
                continue
            if kind == "table":
                self._show_table(page, path)
            else:
                self._show_figure(page, path)

    @staticmethod
    def _show_table(parent: ttk.Frame, path: Path) -> None:
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        data = pd.read_csv(path)
        columns = [str(column) for column in data.columns]
        tree = ttk.Treeview(frame, columns=columns, show="headings")
        y_scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        x_scroll = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        for column in columns:
            tree.heading(column, text=column)
            tree.column(column, width=145, minwidth=100, stretch=False)
        for row in data.itertuples(index=False, name=None):
            values = []
            for value in row:
                if pd.isna(value):
                    values.append("")
                elif isinstance(value, float):
                    values.append(f"{value:.6g}")
                else:
                    values.append(str(value))
            tree.insert("", "end", values=values)
        tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

    @staticmethod
    def _show_figure(parent: ttk.Frame, path: Path) -> None:
        try:
            image = tk.PhotoImage(file=str(path))
        except tk.TclError as error:
            ttk.Label(
                parent,
                text=f"No se pudo mostrar {path.name}: {error}\nArchivo: {path}",
                wraplength=900,
                justify="left",
                padding=20,
            ).pack(anchor="w")
            return

        factor = max(1, math.ceil(image.width() / 1000), math.ceil(image.height() / 650))
        preview = image.subsample(factor, factor)
        canvas = tk.Canvas(parent, highlightthickness=0)
        y_scroll = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        x_scroll = ttk.Scrollbar(parent, orient="horizontal", command=canvas.xview)
        canvas.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        canvas.create_image(0, 0, anchor="nw", image=preview)
        canvas.configure(scrollregion=(0, 0, preview.width(), preview.height()))
        canvas.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        parent.rowconfigure(0, weight=1)
        parent.columnconfigure(0, weight=1)
        parent.image = preview


def iniciar_interfaz(pipeline: Pipeline) -> None:
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise GUIUnavailableError(
            "No se pudo iniciar Tkinter; este entorno no tiene pantalla gráfica."
        ) from error
    LaboratorioGUI(root, pipeline)
    root.mainloop()
