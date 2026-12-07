# Explicación teórica — Laboratorio de confiabilidad de un servicio

## Propósito y reproducibilidad

El laboratorio compara resultados de teoría de muestreo con experimentos Monte Carlo construidos a partir de poblaciones sintéticas conocidas. No intenta estimar parámetros desconocidos de un servicio real: los valores poblacionales están fijados deliberadamente para poder medir discrepancias entre teoría, aproximaciones y simulación. El pipeline principal es `python main.py`; usa semilla `701`, `B = 20 000` repeticiones y deja tablas, figuras y un registro en `outputs/`.

### Conceptos básicos

- **Población:** distribución que modela una latencia individual, por ejemplo, la Normal del Proyecto A.
- **Muestra iid:** variables aleatorias \(Y_1,\ldots,Y_n\) independientes y con la misma distribución poblacional. La independencia y la distribución común son supuestos esenciales de las fórmulas presentadas.
- **Parámetro:** constante de la población, como la media \(\mu\) o la varianza \(\sigma^2\).
- **Estadístico:** función de la muestra, por ejemplo, \(\bar Y\), \(S^2\), o un pivote estandarizado.
- **Distribución muestral:** distribución que tendría un estadístico al repetir muchas veces el muestreo del mismo tamaño \(n\). Las repeticiones simuladas aproximan esta distribución.

La semilla fija el flujo pseudoaleatorio para reproducir los resultados en el mismo entorno y con las mismas versiones de bibliotecas. No convierte las observaciones en datos reales ni elimina el error Monte Carlo.

## Módulos compartidos

### `requirements.txt`

Declara NumPy para generación y operaciones vectorizadas, SciPy para distribuciones y probabilidades, Pandas para tablas, y Matplotlib/Seaborn para figuras. No se requieren dependencias adicionales para exportar las tablas Markdown.

### `src/utils.py`

- Define `SEED = 701`, `B_REPETICIONES = 20_000` y un `np.random.default_rng`, el generador moderno recomendado por NumPy. `crear_rng()` permite entregar un flujo explícito; en `main.py` se comparte un único generador secuencial entre proyectos.
- `reporte_versiones()` registra Python, NumPy, SciPy y Pandas, porque las versiones forman parte del contexto de reproducibilidad.
- `error_estandar_mc(r_hat, B)` calcula
  \[
  EE_{MC}=\sqrt{\frac{\hat r(1-\hat r)}{B}},
  \]
  el error estándar aproximado de una proporción estimada con \(B\) indicadores Bernoulli. Si \(\hat r=0\) o \(1\), advierte expresamente que la fórmula da cero degenerado y no prueba que la incertidumbre real sea nula.
- `guardar_tabla()` exporta cada tabla tanto a CSV como a Markdown; `guardar_figura()` guarda las imágenes a 300 dpi; `imprimir_tabla()` facilita la revisión del resumen por consola.

## Proyecto A — Media muestral y TLC

### Fundamento

Para una muestra iid con media \(\mu\) y varianza finita \(\sigma^2\),
\[
\mathbb E(\bar Y)=\mu,\qquad
\operatorname{Var}(\bar Y)=\frac{\sigma^2}{n},\qquad
EE(\bar Y)=\frac{\sigma}{\sqrt n}.
\]
Estas igualdades son exactas para cualquier \(n\). La media y el error estándar **empíricos** de un conjunto finito de \(B\) réplicas son estimaciones aleatorias; por eso no tienen por qué coincidir exactamente con esos valores.

Si la población es Normal, el Teorema 7.1 da normalidad exacta de la media para cualquier \(n\):
\[
U_n=\frac{\bar Y-\mu}{\sigma/\sqrt n}\sim N(0,1).
\]
Para una población no Normal con varianza finita, el Teorema 7.4 (TLC) establece convergencia en distribución de \(U_n\) hacia \(N(0,1)\) cuando \(n\) crece. No afirma que los datos individuales se vuelvan Normales.

En el caso exponencial de media \(100\), cada observación tiene varianza \(100^2\), y la suma \(T_n=\sum_{i=1}^nY_i\) tiene distribución Gamma con forma \(n\) y escala \(100\). Así,
\[
\mathbb P(U_n>2)=
\mathbb P\!\left(T_n>100n+2(100)\sqrt n\right).
\]
La cola exacta es `gamma.sf(100*n + 2*100*sqrt(n), a=n, scale=100)`. La función de supervivencia `sf` calcula directamente \(1-F(x)\), lo cual es preferible a restar una CDF de uno cuando la cola es pequeña.

### Qué hace `src/proyecto_a.py`

Para cada \(n\in\{5,25,100\}\), genera dos matrices independientes de tamaño \(B\times n\): Normal \(N(100,20^2)\) y Exponencial de escala 100. Cada fila es una muestra iid; la media vectorizada por fila produce \(B\) medias. No se recortan latencias Normales negativas: el recorte modificaría la distribución postulada, su esperanza y sus varianzas. En este modelo \(P(Y_N<0)=\Phi(-5)\), muy pequeña, pero no exactamente cero.

El módulo calcula media y desviación estándar muestral de las medias, las compara con \(\mu\) y \(\sigma/\sqrt n\), estandariza cada media para obtener \(U_n\), y estima la cola \(P(U_n>2)\). La tabla `pa_resumen` contiene la probabilidad Monte Carlo, su \(EE_{MC}\), \(1-\Phi(2)\) y, para la población exponencial, la cola Gamma exacta. La figura `pa_poblaciones.png` presenta las densidades poblacionales; `pa_convergencia_tlc.png` presenta histogramas de \(U_n\), densidad normal de referencia y densidad Gamma exacta transformada para la población exponencial.

### Resultados de la ejecución de referencia

Con Python 3.14.2, NumPy 2.5.5, SciPy 1.18.1, Pandas 3.1.2, semilla `701` y `B=20 000`, se obtuvo:

| Población | n | Media simulada | Media teórica | EE simulado | EE teórico | Cola MC | EE_MC | Cola Normal | Cola Gamma exacta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal | 5 | 100.006 | 100 | 8.8053 | 8.9443 | 0.02090 | 0.001012 | 0.022750 | — |
| Exponencial | 5 | 100.282 | 100 | 44.5320 | 44.7214 | 0.04230 | 0.001423 | 0.022750 | 0.040976 |
| Normal | 25 | 99.9974 | 100 | 3.9950 | 4 | 0.02225 | 0.001043 | 0.022750 | — |
| Exponencial | 25 | 99.9368 | 100 | 19.9191 | 20 | 0.03160 | 0.001237 | 0.022750 | 0.032374 |
| Normal | 100 | 99.9988 | 100 | 1.9939 | 2 | 0.02240 | 0.001046 | 0.022750 | — |
| Exponencial | 100 | 100.036 | 100 | 9.9630 | 10 | 0.02715 | 0.001149 | 0.022750 | 0.027864 |

Las pequeñas diferencias entre la cola simulada y la exacta son compatibles con el error de simulación. Para la Normal, \(U_n\) es exactamente Normal estándar para todo \(n\); la fluctuación de las estimaciones no contradice la igualdad teórica.

## Proyecto B — Ji cuadrada, t, F y diferencia de medias

Las poblaciones A y B son Normales independientes:
\[
A:N(100,20^2),\quad n_A=10;\qquad
B:N(104,15^2),\quad n_B=15.
\]
Se usa la varianza muestral insesgada \(S^2=\sum(Y_i-\bar Y)^2/(n-1)\) (`ddof=1`).

- **Teoremas 7.2 y 7.3:** para una muestra Normal,
  \[
  Q=\frac{(n_A-1)S_A^2}{\sigma_A^2}\sim\chi^2_{n_A-1},
  \]
  y \(\bar Y_A\) y \(S_A^2\) son independientes. La independencia implica covarianza cero y, con varianzas finitas, correlación poblacional cero; la correlación simulada se aproxima a cero.
- **Definición 7.2 (t de Student):**
  \[
  T=\frac{\bar Y_A-\mu_A}{S_A/\sqrt{n_A}}\sim t_{n_A-1}.
  \]
- **Definición 7.3 (F de Snedecor):**
  \[
  F=\frac{S_A^2/\sigma_A^2}{S_B^2/\sigma_B^2}
  \sim F_{n_A-1,n_B-1}.
  \]
  La independencia de las muestras normales sustenta la independencia de los términos ji-cuadrado del cociente.
- **Diferencia de medias:** \(D=\bar Y_A-\bar Y_B\) tiene distribución exacta Normal, con
  \[
  \mathbb E(D)=100-104=-4,\quad
  \operatorname{Var}(D)=20^2/10+15^2/15=55.
  \]
  La probabilidad solicitada es \(P(D>0)=1-\Phi((0+4)/\sqrt{55})\).

`src/proyecto_b.py` genera matrices \(B\times n_A\) y \(B\times n_B\), obtiene medias y varianzas por fila y calcula \(Q,T,F,D\). La tabla `pb_pivotes` compara cuantiles empíricos y teóricos de orden 0.95; `pb_diferencia` registra correlación y probabilidad de cola. `pb_pivotes_y_diferencia.png` contrasta histogramas con densidades teóricas y `pb_correlacion_media_var.png` muestra la relación entre \(\bar Y_A\) y \(S_A^2\).

Resultados de referencia: cuantiles 0.95 simulados/teóricos: \(Q=16.765/16.919\), \(T=1.862/1.833\), \(F=2.660/2.646\). La correlación muestral entre media y varianza de A fue `0.000639`. Para \(D\), la estimación de \(P(D>0)\) fue `0.2934`, \(EE_{MC}=0.003220\), frente al valor teórico `0.294819`.

## Proyecto C — Aproximación normal a la binomial

Si \(Y\sim\operatorname{Bin}(n,p)\), entonces \(\mathbb E(Y)=np\) y \(\operatorname{Var}(Y)=npq\), donde \(q=1-p\). El proyecto fija
\[
k=\left\lceil np+\sqrt{npq}\right\rceil
\]
y compara la cola binomial exacta \(P(Y\ge k)\) con una aproximación Normal. Sin corrección se usa \(P(N\ge k)\); con corrección de continuidad se usa \(P(N\ge k-0.5)\), donde \(N\sim N(np,npq)\). La corrección aproxima el límite entre el valor entero \(k-1\) y el valor entero \(k\). El criterio práctico de Wackerly implementado es \(n>9\max(p,q)/\min(p,q)\); es una regla de diagnóstico, no una garantía de precisión universal.

`src/proyecto_c.py` calcula las dos aproximaciones, la cola exacta, una estimación Monte Carlo y su error estándar para \(p\in\{0.02,0.10,0.50\}\), \(n\in\{25,100,500\}\). La tabla `pc_aproximacion_binomial` incluye errores absolutos y veredicto del criterio; la figura `pc_errores_binomial.png` traza el error según \(n\) y \(p\).

El diseño de muestra para estimar la media Normal con \(\sigma=20\), margen \(d=4\) y confianza 0.95 usa
\[
n=\left\lceil\left(\frac{z_{0.975}\sigma}{d}\right)^2\right\rceil
=\lceil96.036\ldots\rceil=97.
\]
El módulo contrasta \(n=96\) con \(n=97\) mediante el evento \(|\bar Y-100|\le4\), e informa probabilidades simuladas, sus errores MC y valores teóricos exactos. En la ejecución de referencia: \(n=96\), probabilidad MC `0.9480` y teórica `0.949956`; \(n=97\), MC `0.9515` y teórica `0.951135`. La comprobación simulada respalda el diseño en esta ejecución; el valor teórico confirma que 97 es el menor entero que satisface la meta bajo el modelo.

## Incertidumbre Monte Carlo e interpretación

Cada réplica de un evento es un indicador Bernoulli; por ello su proporción tiene error estándar aproximado \(\sqrt{\hat r(1-\hat r)/B}\). Este mide el ruido numérico de estimar una probabilidad mediante simulación, no la variabilidad de la estadística original. Para reducirlo a la mitad se necesita aproximadamente cuadruplicar \(B\). El tamaño de muestra \(n\), en cambio, modifica la distribución del estadístico: por ejemplo, reduce \(EE(\bar Y)\) como \(1/\sqrt n\) y, en el caso no Normal, hace más precisa la aproximación del TLC.

## `main.py` y estructura de resultados

`main.py` abre por defecto la interfaz gráfica de `src/gui.py`. Desde ella se ejecutan A, B y C en segundo plano, se consulta el registro de consola y se exploran las tablas y figuras en pestañas. El backend Agg genera las imágenes PNG sin crear ventanas adicionales dentro del hilo de simulación. `python main.py --cli` ejecuta el pipeline sin la interfaz; `ejecutar_pipeline()` reporta las versiones, crea un generador con semilla 701 y duplica la salida en `outputs/resumen_ejecucion.txt`. Las funciones de proyecto guardan las tablas en CSV/Markdown y las figuras en `outputs/figuras/`.
