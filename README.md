# Electrofacies no supervisadas

**Omar Alejandro Palacio Ojeda, geólogo UIS**

El repositorio presenta un flujo de agrupamiento de registros de pozo que integra lectura de LAS, asignación de formaciones, revisión de calidad, transformación de variables y cuatro enfoques de aprendizaje no supervisado. La preparación compartida permite cambiar el transformador y el escalador desde un solo bloque y ejecutar cada algoritmo por separado. Los perfiles, cruces y distribuciones conservan las unidades petrofísicas originales para examinar la continuidad vertical y las firmas de los grupos.

La evaluación reúne cuatro filtros y registra la configuración y las métricas de cada corrida en una bitácora editable. Esto facilita revisar cómo se obtuvo cada agrupamiento y documentar la elección del modelo base. El ejemplo utiliza exclusivamente registros sintéticos reproducibles.

![Perfil de K-Means](figuras/perfil_kmeans.png)

![Diagramas cruzados de GMM](figuras/cruces_gmm.png)

## Guía de uso

Instala las dependencias desde la carpeta del proyecto.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Abre [electrofacies.ipynb](electrofacies.ipynb) y ejecuta las celdas de preparación. Los bloques de K-Means, DBSCAN, GMM y SOM + K-Means se pueden ejecutar por separado después de preparar la matriz común. Al cambiar las curvas, el transformador o el escalador, vuelve a ejecutar la preparación y el modelo que quieras evaluar.

Los LAS sintéticos se encuentran en `entradas/las` y los intervalos estratigráficos en `entradas/topes_pozos.xlsx`. Los registros usan profundidad en pies con paso de 0,5 ft. Para regenerar el ejemplo con la semilla incluida, ejecuta `python generar_datos.py`. El generador vuelve a escribir esas entradas.

## Lectura y control de calidad

Los registros se ordenan por pozo y profundidad. Se validan duplicados, unidades de profundidad e intervalos de formación. La interpolación lineal se limita a vacíos internos de hasta 5 ft por curva y pozo, con un límite editable. Los vacíos mayores se conservan como ausentes. La diferencia entre calibre y diámetro de broca, los histogramas, los diagramas de caja y la continuidad vertical ayudan a revisar posibles efectos instrumentales. Un valor extremo requiere interpretación en contexto.

## Transformación y escalado

La lista de curvas base y las opciones `TRANSFORMADOR`, `ESCALADOR` y `LOG_RD` se editan al comienzo del notebook. Solo se calcula la combinación seleccionada. Los datos originales se conservan y las filas de la matriz procesada mantienen sus índices para asociar las etiquetas con sus profundidades.

Yeo-Johnson se aplica sin estandarización interna para permitir elegir el escalador por separado. StandardScaler centra y escala por desviación estándar; RobustScaler utiliza mediana y rango intercuartílico; MinMaxScaler lleva los valores al intervalo configurado por defecto. QuantileTransformer modifica la distribución mediante cuantiles y ya realiza una transformación de escala. Generalmente puede combinarse con escalado adicional desactivado. Log10 requiere valores positivos. Si se aplica a todas las curvas, desactiva la transformación previa de RD para evitar un doble logaritmo.

Los histogramas, diagramas de caja, asimetrías y correlaciones permiten observar los datos. El algoritmo utiliza la matriz procesada. Los perfiles, cruces y diagramas petrofísicos utilizan las curvas en unidades originales.

## Modelos

K-Means agrupa muestras alrededor de centroides. El método del codo muestra la evolución de la inercia y orienta la selección de K. DBSCAN identifica regiones densas mediante `eps` y `min_samples`; la etiqueta −1 indica ruido. GMM aproxima la distribución con una mezcla de componentes gaussianos y permite comparar cantidades de componentes mediante BIC.

SOM organiza prototipos en una cuadrícula con vecindad. Cada muestra se asocia a su neurona ganadora y la matriz U representa distancias entre neuronas vecinas. K-Means agrupa los pesos de las neuronas para producir las etiquetas finales. El ejemplo usa una cuadrícula pequeña para facilitar su ejecución; tamaño e iteraciones son editables.

## Evaluación y bitácora

El filtro visual revisa la distribución vertical de grupos junto con las formaciones y los registros. Los cruces NPHI–RHOB, RHOB–GR y GR–RD permiten inspeccionar separación y solapamiento. Se pueden añadir pares a `CRUCES` en el módulo de métodos.

El filtro petrofísico examina la coherencia de las firmas mediante propiedades y diagramas de caja. La asignación de nombres geológicos requiere contrastar esas firmas con el contexto disponible. Finalmente, Silhouette, Davies-Bouldin y Calinski-Harabasz aportan evidencia estadística. En DBSCAN las métricas se calculan sin el ruido cuando existen al menos dos grupos válidos. Las métricas dependen de las variables, el escalado y las muestras usadas.

Cada ejecución agrega una fila a `bitacora_modelos.xlsx` con parámetros, curvas, métricas y campos editables para comentar cada filtro y registrar la selección. Las observaciones se completan manualmente. Para evitar duplicados involuntarios, revisa las filas antes de repetir corridas.

Si un grupo reúne firmas petrofísicas distintas, puede considerarse una subdivisión. Los subgrupos deben revisarse nuevamente con los cuatro filtros. Esta operación queda planteada como extensión del análisis.

## Referencias metodológicas

- MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations.
- Ester, M., Kriegel, H.-P., Sander, J. y Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise.
- Dempster, A. P., Laird, N. M. y Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm.
- Kohonen, T. (1982). Self-organized formation of topologically correct feature maps.

El código se distribuye bajo la licencia [MIT](LICENSE). Para citarlo, consulta [CITATION.cff](CITATION.cff).
