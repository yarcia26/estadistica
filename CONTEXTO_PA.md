# Defensa oral — Proyecto A: media muestral y TLC

## Idea central

El Proyecto A compara dos modelos para latencias individuales con la misma media poblacional 100: una población Normal \(N(100,20^2)\) y una población Exponencial de media y desviación estándar 100. Para cada tamaño \(n=5,25,100\), se simulan 20 000 muestras iid. La pregunta no es si ambas poblaciones individuales tienen forma Normal —no la tienen—, sino cómo se distribuye su media muestral estandarizada:
\[
U_n=\frac{\bar Y-100}{\sigma/\sqrt n}.
\]
La media y el error estándar de \(\bar Y\) tienen las mismas fórmulas exactas para ambos modelos. Lo que cambia es la forma de la distribución muestral: Normal exacta en el primer caso, convergencia asintótica en el segundo.

## Arquitectura y funcionamiento de `src/proyecto_a.py`

### Preparación y control de la simulación

`ejecutar_proyecto_a(B=20_000, rng=None)` acepta el número de réplicas y un generador aleatorio. Si no se pasa uno, crea un generador reproducible con semilla 701. El programa principal sí le pasa un generador común, de modo que toda la ejecución tenga un flujo aleatorio reproducible y no se reinicie la semilla entre proyectos.

Se fijan \(\mu=100\), desviación estándar Normal 20, desviación estándar Exponencial 100 y los tamaños \(n=(5,25,100)\). Se valida que \(B\ge2\), se crean las carpetas de resultados y se preparan estructuras para las filas de la tabla y los valores estandarizados que alimentarán las gráficas.

### Generación vectorizada de las muestras

Para cada \(n\), las llamadas equivalen conceptualmente a:

```python
normal_samples = rng.normal(100, 20, size=(B, n))
exponential_samples = rng.exponential(100, size=(B, n))
```

Cada arreglo tiene \(B\) filas y \(n\) columnas. La fila \(b\) es una muestra aleatoria completa; las columnas son sus observaciones. NumPy genera los valores de manera vectorizada, sin un bucle Python por réplica. La independencia entre los valores generados representa el supuesto iid del modelo.

**No se recortan las observaciones Normales negativas.** Recortar una simulación a cero la convertiría en una distribución truncada/censurada, ya no en \(N(100,20^2)\), alterando la media, la varianza y todas las comparaciones. Para el modelo fijado, \(P(Y_N<0)=\Phi(-5)\approx2.87\times10^{-7}\): es una limitación física del modelo Normal para latencias, pero el efecto aquí es diminuto y mantenerlo permite probar la teoría Normal exacta.

### Medias, estandarización y probabilidades

La operación `draws.mean(axis=1)` calcula una media por fila, es decir, \(B\) realizaciones de \(\bar Y\). Para cada población se calcula

```python
standardized = (means - MU) / (sigma / np.sqrt(n))
```

La división usa el error estándar teórico. La media y la desviación estándar muestrales de las \(B\) medias se comparan respectivamente con \(\mu\) y \(\sigma/\sqrt n\). Son resúmenes empíricos, que fluctúan de ejecución a ejecución si se cambia la semilla; las igualdades de esperanza y varianza son propiedades teóricas, no promesas de igualdad exacta en una tabla finita.

La proporción `mean(standardized > 2)` estima \(P(U_n>2)\). `error_estandar_mc()` cuantifica la incertidumbre de esa proporción con \(\sqrt{\hat r(1-\hat r)/B}\). La referencia normal común es `norm.sf(2)`, igual a \(1-\Phi(2)\approx0.0227501\).

Para la Exponencial, la suma de \(n\) variables exponenciales independientes de escala 100 tiene distribución Gamma con forma \(n\) y escala 100. La condición \(U_n>2\) equivale a
\[
\sum_{i=1}^nY_i>100n+200\sqrt n.
\]
Por eso `gamma.sf(100*n + 2*100*np.sqrt(n), a=n, scale=100)` devuelve la cola exacta, sin aproximarla por una simulación. La función `sf` es la función de supervivencia \(P(T_n>x)\) calculada directamente.

### Tablas y gráficas

La tabla se guarda en `outputs/tablas/pa_resumen.csv` y `.md`. `pa_poblaciones.png` muestra las densidades poblacionales. `pa_convergencia_tlc.png` es una cuadrícula 2 × 3: filas Normal/Exponencial, columnas \(n=5,25,100\). En cada panel hay un histograma de valores \(U_n\) y una densidad \(N(0,1)\); en los paneles exponenciales se agrega la densidad exacta Gamma transformada a escala de \(U_n\). Si \(x\) representa \(U_n\), la densidad transformada es
\[
f_{U_n}(x)=f_{\Gamma(n,100)}(100n+100\sqrt n\,x)\,(100\sqrt n),
\]
donde el último factor es el jacobiano de la transformación.

## Resultados de referencia e interpretación

Ejecución con semilla 701, \(B=20\,000\), Python 3.14.2, NumPy 2.5.5, SciPy 1.18.1 y Pandas 3.1.2:

| Población | n | Media simulada (teórica) | EE simulado (teórico) | \(P(U_n>2)\) MC ± \(EE_{MC}\) | Normal | Gamma exacta |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 5 | 100.006 (100) | 8.805 (8.944) | 0.02090 ± 0.00101 | 0.022750 | — |
| Normal | 25 | 99.997 (100) | 3.995 (4) | 0.02225 ± 0.00104 | 0.022750 | — |
| Normal | 100 | 99.999 (100) | 1.994 (2) | 0.02240 ± 0.00105 | 0.022750 | — |
| Exponencial | 5 | 100.282 (100) | 44.532 (44.721) | 0.04230 ± 0.00142 | 0.022750 | 0.040976 |
| Exponencial | 25 | 99.937 (100) | 19.919 (20) | 0.03160 ± 0.00124 | 0.022750 | 0.032374 |
| Exponencial | 100 | 100.036 (100) | 9.963 (10) | 0.02715 ± 0.00115 | 0.022750 | 0.027864 |

**Lectura de la tabla.** Las medias se acercan a 100 y los errores estándar empíricos a los valores teóricos, pero las discrepancias pequeñas son normales al tener un número finito de réplicas. El error estándar baja con \(n\): de \(20/\sqrt5\approx8.944\) a 2 para la población Normal y de \(100/\sqrt5\approx44.721\) a 10 para la Exponencial.

En el modelo Normal, la distribución de \(U_n\) es exactamente \(N(0,1)\) para cada \(n\), de manera que la probabilidad teórica es siempre \(0.0227501\). La simulación da `0.02090`, `0.02225` y `0.02240`; tales fluctuaciones son del orden de sus errores MC (aprox. 0.0010).

En el modelo Exponencial, la asimetría positiva se conserva en las medias estandarizadas, sobre todo con \(n\) pequeño. Por eso la cola derecha parte más alta: simulada `0.04230` para \(n=5\), frente a la cola Normal `0.02275`. Al subir \(n\), la cola exacta Gamma baja de `0.040976` a `0.032374` y luego `0.027864`, acercándose a \(0.02275\). La simulación (`0.04230`, `0.03160`, `0.02715`) reproduce la tendencia dentro de su incertidumbre Monte Carlo. En esta cola la convergencia es visible, pero todavía no es igualdad para \(n=100\).

En la figura de convergencia, el histograma Normal debe seguir la curva \(N(0,1)\) desde \(n=5\). En la fila Exponencial se aprecia una forma más sesgada con \(n=5\), cada vez más simétrica con \(n=25\) y \(n=100\). La línea Gamma exacta es una referencia finita-muestral más precisa que la aproximación Normal para esa población.

### Diferencia entre \(n\) y \(B\)

- **\(n\)** es el número de observaciones que componen cada muestra. Cambia la ley de \(\bar Y\), reduce \(EE(\bar Y)=\sigma/\sqrt n\) y gobierna la aproximación del TLC para la Exponencial.
- **\(B\)** es el número de muestras simuladas. Aumentarlo reduce el ruido de la estimación Monte Carlo aproximadamente como \(1/\sqrt B\); por ejemplo, cuadruplicarlo reduce a la mitad \(EE_{MC}\). No cambia las distribuciones teóricas, no hace más Normal a una media individual y no sustituye el aumento de \(n\).

## Limitaciones y supuestos críticos

1. **Latencias no iid:** picos de tráfico autocorrelacionados, cambios de carga o deriva temporal rompen la independencia y posiblemente la distribución común. Entonces \(\operatorname{Var}(\bar Y)=\sigma^2/n\) puede no aplicar y el error estándar puede ser subestimado. Harían falta modelos de series temporales, bloques, remuestreo por bloques o errores estándar que contemplen dependencia.
2. **El TLC no garantiza precisión uniforme en las colas.** La regla “\(n>30\)” no es mágica: la rapidez depende de la asimetría y las colas de la población y del evento que se estudia. Para probabilidades extremas pueden requerirse tamaños mayores, aproximaciones especializadas o cálculo exacto, como la Gamma de este laboratorio.
3. **Normal para latencias:** la Normal admite números negativos. Aunque para \(N(100,20^2)\) la probabilidad negativa es casi cero, no es un modelo físicamente exacto para duraciones. Una Lognormal o Gamma podría ser más adecuada para datos reales, pero cambiaría el experimento teórico.
4. **Monte Carlo finito:** con \(B=20\,000\), la cola puede tener error apreciable; una proporción observada de cero no prueba probabilidad cero. Las cifras dependen de la semilla y el generador, aunque el código fija ambos para reproducibilidad.
5. **Poblaciones sintéticas:** los resultados validan fórmulas bajo supuestos conocidos; no bastan para afirmar confiabilidad empírica de un servicio productivo.

## Guion cronometrado (9 minutos)

### 0:00–1:30 — Problema y modelos

“Este laboratorio estudia la latencia de un servicio como variable aleatoria. Para comprobar teoría frente a datos, fijamos parámetros poblacionales conocidos: media 100; una población Normal con desviación estándar 20 y otra Exponencial con media 100. La Exponencial es marcadamente asimétrica. Así podemos separar una distribución muestral exactamente Normal de otra que solo converge a la Normal por el TLC.”

“El objetivo no es modificar latencias ni ajustar un modelo real, sino ver qué propiedades conserva la media muestral y cómo se comporta su cola.”

### 1:30–3:30 — Método y reproducibilidad

“Para cada \(n=5,25,100\), genero 20 000 muestras iid. Cada fila de la matriz NumPy contiene una muestra, y el promedio por fila produce 20 000 valores de \(\bar Y\). La semilla 701 y el generador `default_rng` permiten reproducir el flujo pseudoaleatorio.”

“La esperanza de la media es 100 y su error estándar es \(\sigma/\sqrt n\). Estandarizo cada media como \(U_n=(\bar Y-\mu)/(\sigma/\sqrt n)\). Estimo la cola \(P(U_n>2)\) mediante la proporción que supera 2 e informo su error Monte Carlo.”

“Para comparar con teoría uso \(1-\Phi(2)=0.02275\). Además, en la Exponencial la suma es Gamma con forma \(n\) y escala 100. `gamma.sf` calcula directamente su probabilidad exacta de exceder el umbral \(100n+200\sqrt n\).”

### 3:30–6:30 — Tablas y figuras

“Primero, las medias simuladas son cercanas a 100 y los errores empíricos cercanos al teórico. Por ejemplo, para la Normal el error estándar pasa de 8.805 con \(n=5\) a 1.994 con \(n=100\); el valor teórico pasa de 8.944 a 2. Para la Exponencial, el valor teórico disminuye de 44.721 a 10.”

“En la población Normal, el estadístico \(U_n\) es Normal estándar exactamente para cualquier tamaño de muestra. La cola teórica no cambia: 0.02275. Las estimaciones 0.02090, 0.02225 y 0.02240 varían por el Monte Carlo.”

“La Exponencial no tiene esa normalidad exacta. Con \(n=5\), la cola Gamma es 0.04098, casi el doble de la cola Normal. Para \(n=25\) es 0.03237 y para \(n=100\), 0.02786. La simulación da 0.04230, 0.03160 y 0.02715. Se observa que la asimetría de la media estandarizada disminuye y la cola se acerca a la referencia Normal.”

“En la cuadrícula, la fila Normal coincide con la curva normal incluso con cinco observaciones. La fila Exponencial exhibe sesgo a la derecha al principio; conforme crece \(n\), su histograma se aproxima a \(N(0,1)\). La Gamma exacta explica la distribución que realmente tiene cada suma finita.”

### 6:30–8:30 — \(n\), \(B\) y limitaciones

“Es importante distinguir dos tamaños. \(n\) controla la distribución de la estadística: hace decrecer su error estándar como \(1/\sqrt n\) y mejora la aproximación del TLC. \(B\) solo determina cuántas veces repetimos el experimento simulado; su error de proporción decrece como \(1/\sqrt B\). Más simulaciones no arreglan una muestra pequeña ni alteran la teoría.”

“El análisis supone latencias iid. Si hay autocorrelación en los picos de tráfico o cambios de régimen, el error estándar simple puede ser incorrecto. Tampoco basta afirmar que \(n>30\): la convergencia de las colas depende de la población y puede ser más lenta que la convergencia del centro.”

“Finalmente, la Normal permite latencias negativas. En este ejemplo su probabilidad es extremadamente pequeña, pero físicamente el modelo no es perfecto. No las recortamos porque eso cambiaría la población que queremos estudiar; para datos reales se podría evaluar una Gamma o Lognormal.”

### 8:30–9:30 — Conclusión

“La conclusión es que las fórmulas de esperanza y error estándar de la media son válidas exactamente bajo los dos modelos. La normalidad de la media es exacta si la población es Normal y asintótica para la Exponencial. El cálculo Gamma aporta una referencia exacta para las colas finitas, y el Monte Carlo, acompañado por su error estándar, verifica esa teoría sin confundir incertidumbre de simulación con variabilidad muestral. Los supuestos del modelo son esenciales antes de trasladar cualquier conclusión a un servicio real.”

## Seis preguntas probables del jurado

### 1. ¿Por qué usamos una distribución Gamma para la suma exponencial?

La suma de \(n\) Exponenciales iid con escala 100 tiene distribución Gamma con forma \(n\) y escala 100. La Gamma es la distribución exacta de la suma; por eso permite obtener la cola de \(U_n\) sin aproximación ni ruido Monte Carlo.

### 2. ¿El TLC hace que los tiempos individuales se vuelvan Normales?

No. El TLC habla de la distribución de la suma o media estandarizada al repetir muestras y aumentar \(n\). Los tiempos individuales siguen siendo Exponenciales en ese modelo; son las medias muestrales las que se aproximan en distribución a una Normal.

### 3. ¿Por qué no eliminamos las latencias negativas generadas por la Normal?

Porque recortarlas alteraría el modelo \(N(100,20^2)\) y sus propiedades teóricas, dejando de probar normalidad exacta. La probabilidad negativa es \(\Phi(-5)\), aproximadamente \(2.87\times10^{-7}\), muy pequeña para estos parámetros. Reconocemos que la Normal es una idealización para tiempos no negativos.

### 4. ¿Por qué la cola exponencial es mayor que la normal para \(n=5\)?

La Exponencial tiene fuerte asimetría positiva. Una desviación de dos errores estándar hacia la derecha es más probable en una media de solo cinco observaciones que bajo una Normal. Al crecer \(n\), la asimetría de la media disminuye por el TLC.

### 5. ¿Qué significa el error estándar Monte Carlo y qué no significa?

Es la incertidumbre aproximada de la proporción simulada por usar un número finito \(B\) de réplicas. No es el error estándar de \(\bar Y\), ni mide variabilidad de las latencias. Se reduce al aumentar \(B\), mientras que \(EE(\bar Y)=\sigma/\sqrt n\) depende de \(n\).

### 6. ¿Basta con \(n>30\) para confiar en la aproximación normal, especialmente en colas?

No. Es una heurística, no un teorema uniforme. La velocidad de convergencia depende de la asimetría y las colas; los eventos extremos pueden requerir muestras mayores. Aquí, aun con \(n=100\), la cola Gamma exponencial (`0.02786`) todavía difiere de \(0.02275\), y precisamente por eso se contrasta con la probabilidad exacta.
