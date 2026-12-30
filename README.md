# Electrofacies no supervisadas en Python

**Omar Alejandro Palacio Ojeda**  
Geólogo de la Universidad Industrial de Santander (UIS)

Las electrofacies permiten agrupar intervalos de pozo con respuestas petrofísicas similares. Su interpretación ayuda a priorizar intervalos para estudios posteriores, reconocer cambios en las respuestas de los registros y descartar de una primera revisión aquellos grupos que no cumplen los criterios de interés. Estas decisiones requieren contrastar las agrupaciones con la geología y otras evidencias disponibles.

El flujo aplica transformaciones y escalado comunes a las curvas seleccionadas para identificar clústeres mediante K-Means, DBSCAN, GMM y SOM con K-Means. Los clústeres se interpretan como posibles electrofacies después de revisar su continuidad en profundidad, los diagramas cruzados, la coherencia petrofísica y el apoyo estadístico. La bitácora permite registrar esa revisión entre corridas.

## Guía de uso

### Preparación de los datos

La carpeta `entradas/` contiene los registros LAS del ejemplo y la tabla de topes. Los LAS requieren profundidad en pies con paso uniforme de **0,5 ft** y las curvas GR, NPHI, RHOB y RD. Los topes asignan una formación a cada muestra a partir del identificador del pozo y los límites de profundidad. La carga revisa las unidades, el paso, las profundidades duplicadas y los intervalos solapados. NPHI se admite en fracción o porcentaje y se convierte a fracción.

La cobertura muestra las muestras presentes y ausentes por pozo y curva. En `RECORTES` se configuran los límites de las curvas que requieren acondicionamiento. Si el calibre supera el diámetro de broca, conviene revisar también los demás registros en ese intervalo antes de decidir otros recortes.

Después se interpolan linealmente los vacíos internos de hasta **5 ft** por curva y pozo en GR, NPHI, RHOB y RD. El espesor corresponde al número de muestras ausentes multiplicado por 0,5 ft. El perfil de huecos distingue en gris los datos disponibles, en verde los interpolados y en rojo los pendientes. El límite se ajusta en `LIMITE_INTERPOLACION_FT`.

Los vacíos mayores y los extremos sin dos referencias permanecen ausentes. Su reconstrucción requiere revisar la causa y contrastar con registros auxiliares y la geología. Antes del entrenamiento, la preparación informa el pozo, la profundidad y la curva de los datos que requieren corrección.

### Transformación y agrupamiento

Los histogramas, los diagramas de caja y la matriz de correlación permiten revisar las distribuciones, los extremos y las relaciones entre los registros disponibles. Las curvas auxiliares y las propiedades derivadas se muestran para inspección y solo se usan en el agrupamiento si se seleccionan expresamente en `CURVAS_BASE`.

En un bloque común se eligen el transformador, el escalador y el tratamiento logarítmico de RD. Las distribuciones antes y después del procesamiento ayudan a revisar el efecto de esa elección. Las curvas en sus unidades originales se conservan para interpretar las figuras. El agrupamiento utiliza los datos transformados y escalados.

K-Means agrupa por proximidad a centroides. La curva del codo muestra la inercia para distintos valores de K y orienta su elección visual. El número de grupos se modifica en la celda del modelo.

DBSCAN identifica regiones densas. `EPS` define el radio de vecindad en el espacio preparado y `MIN_SAMPLES` la cantidad mínima de muestras para formar una región densa. La etiqueta −1 identifica el ruido.

GMM representa los grupos mediante componentes gaussianos. La curva BIC permite comparar distintos números de componentes considerando el ajuste y la complejidad. `K_GMM` se modifica en la celda del modelo.

SOM organiza las muestras en una malla de neuronas y K-Means agrupa sus pesos. La matriz U muestra las distancias entre neuronas vecinas. `LADO_SOM`, `ITERACIONES_SOM` y `K_SOM` controlan la malla, el entrenamiento y el número de grupos de neuronas.

### Evaluación de las electrofacies

El filtro visual revisa la continuidad y distribución de los grupos en profundidad. Los diagramas de caja y los cruces NPHI–RHOB, GR–RHOB y GR–RD ayudan a examinar las distribuciones y la separación entre grupos. Se pueden incorporar otros cruces según los registros disponibles.

El filtro petrofísico contrasta las respuestas de cada grupo con la literatura y el contexto geológico. La interpretación considera varias curvas y los posibles efectos del hueco. Sin verificación independiente, la identificación litológica es inferida.

El filtro estadístico aporta una comparación final mediante Silhouette, Davies-Bouldin y Calinski-Harabasz. Las métricas se interpretan junto con los demás filtros y el criterio geológico. Silhouette se estima con hasta 2.000 muestras. En DBSCAN se informa el porcentaje de ruido y las métricas se calculan sin las etiquetas −1.

La bitácora `bitacora_modelos.xlsx` es una plantilla independiente para registrar la configuración y las observaciones de cada filtro por corrida. El notebook no escribe en ella.

### Ejecución

Desde la carpeta del proyecto, instala las dependencias con

```bash
python -m pip install -r requirements.txt
```

Abre `electrofacies.ipynb` en Jupyter o VS Code y ejecuta las celdas en orden. Para usar registros propios, conserva los nombres de las curvas, sus unidades y la estructura de la tabla de topes.

### Revisión final y posible subclusterización

Una agrupación requiere revisión cuando reúne respuestas petrofísicas distintas, presenta cruces con poblaciones superpuestas o muestra una distribución en profundidad difícil de conciliar con la geología. Los diagramas de caja pueden revelar dispersión amplia y los cruces pueden mostrar subgrupos. Ninguna de estas señales demuestra por sí sola que existan electrofacies diferentes.

También conviene revisar si el grupo está dominado por valores extremos, intervalos con ensanchamiento del hueco, ruido o problemas de correlación entre registros. Una buena métrica estadística puede acompañar una agrupación con escasa coherencia petrofísica. En estos casos se revisan los registros y la calidad de los datos antes de interpretar el grupo.

Si las agrupaciones iniciales mantienen firmas distintas dentro de un mismo clúster, se puede evaluar una subclusterización dirigida a ese grupo. Se pueden probar K-Means, DBSCAN, GMM o SOM con K-Means sobre sus muestras, según la forma y densidad observadas. Aumentar K en todo el conjunto no garantiza separar las firmas mezcladas.

Las subdivisiones se contrastan de nuevo mediante perfiles en profundidad, diagramas cruzados, referencias petrofísicas y métricas estadísticas. Se aceptan como posibles electrofacies cuando muestran respuestas diferenciables y compatibles con el contexto geológico. Si la separación depende principalmente del ruido o carece de respaldo, se conserva la incertidumbre y se registra la revisión en la bitácora.

### Referencias

Andersen, M. A. (2016). The defining series: Basic well log interpretation. *Oilfield Review*.

Kansas Geological Survey. (2017). *Geological log analysis: Nuclear porosity logs*.

Priisholm, S. y Michelsen, O. (1978). *The use of porosity logs in lithology determination*. https://data.geus.dk/pure-pdf/1978_Priisholm_The_use_of_porosity_logs.pdf

## Licencia y citación

El proyecto se distribuye bajo la licencia MIT. Para citarlo, consulta `CITATION.cff` o usa «Cite this repository» en GitHub.
