# Laboratorio de confiabilidad de un servicio

Proyecto reproducible de Estadística Inferencial (CA0701) que compara resultados teóricos y simulaciones Monte Carlo para distribuciones muestrales, pivotes y aproximación normal a la binomial.

## Instalación y ejecución

Se recomienda Python 3.10 o superior. Desde la raíz del proyecto:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python main.py                   # abre la interfaz gráfica
python main.py --cli             # ejecuta en terminal
```

La interfaz Tkinter permite ejecutar el pipeline, consultar el registro, explorar las tablas y ver las figuras dentro de la aplicación. El laboratorio usa la semilla `701` y `B = 20 000` repeticiones por experimento. Los archivos también se guardan en `outputs/tablas/`, `outputs/figuras/` y `outputs/resumen_ejecucion.txt`. En entornos remotos o sin pantalla, `python main.py` informa que no hay interfaz disponible y ejecuta el modo terminal; también se puede solicitar directamente con `--cli`. Si Tkinter falta en Linux, instala el paquete del sistema `python3-tk`.

## Estructura

```text
.
├── main.py
├── requirements.txt
├── src/
│   ├── utils.py
│   ├── proyecto_a.py
│   ├── proyecto_b.py
│   └── proyecto_c.py
├── outputs/
│   ├── figuras/
│   ├── tablas/
│   └── resumen_ejecucion.txt
├── EXPLICACION_TEORICA.md
└── CONTEXTO_PA.md
```

Los archivos de documentación describen el fundamento estadístico y la defensa oral del Proyecto A. Se pueden ejecutar también los módulos individuales, por ejemplo `python -m src.proyecto_a`.
