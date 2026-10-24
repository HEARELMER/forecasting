# Preparación diaria de precios de papa Canchán

## Alcance y procedencia

Auditoría, integración, descripción y hold-out cronológico. Sin modelos, validación interna,
ventanas supervisadas, rezagos, horizonte, imputación, escalado ni selección de variables.
El notebook `notebooks/01_preparacion_canchan.ipynb` es el entregable principal.

Se usaron los cuatro CSV locales: Lima realmente se llama `mlima_precio_canchan.csv`.
Sus cuatro compañeros `.xls` son HTML (latin1), no hojas Excel binarias. Permiten confirmar
Papa Canchan y cotejar **todos los precios CSV por fecha**, incluidos minoristas y faltantes;
las discrepancias se conservan y se señalan, sin inventar un valor corregido.
Los CSV son ASCII compatibles con UTF-8, separados por coma; Ayacucho tiene espacios en
encabezados y valores. Se conservan texto de fecha, precios originales, fila CSV (cabecera=1),
unidades, equivalencias y rutas en detalles intermedios. Los SHA-256 y encabezados exactos
están en `data/interim/metadatos_preparacion.json`. No se alteraron raw ni cambios ajenos.
Los reportes regionales incluyen datos anteriores a 2015: se usan solo como respaldo de los
CSV entregados, sin ampliar silenciosamente el universo. No consta URL de descarga ni
entidad emisora en estos archivos: no se atribuye una fuente institucional por conjetura.

## Significado y unidades

En esta sesión el usuario confirmó que Lima corresponde al mismo concepto que las otras fuentes: precio mayorista, soles por kilogramo. El HTML de Lima solo acredita Lima Metropolitana y una leyenda genérica S/. x Kg., S/. x Lt. o S/. x Unid. El nombre de un establecimiento específico y la metodología del promedio no constan.

Las regiones distinguen promedio mayorista de promedio minorista; se elige **mayorista**.
No se calcula (mínimo + máximo)/2. Los reportes no desagregan establecimientos ni calidades;
se conserva su promedio publicado sin una agregación adicional. La metodología de ese
promedio y los establecimientos concretos siguen pendientes de documentación.
Soles/PEN se registran como confirmación del usuario; los HTML regionales verifican masa.

| fuente | unidad_original | equivalencia_kg | filas |
| --- | --- | --- | --- |
| ayacucho |  |  | 5 |
| ayacucho | Kilogramo | 1.00 | 1267 |
| huanuco | Kilogramo | 1.00 | 1678 |
| junin |  |  | 6 |
| junin | Kilogramo | 1.00 | 831 |
| junin | Saco normal | 100.00 | 571 |
| lima | kg (confirmación del usuario) | 1 | 4286 |

Junín tiene **571 cotizaciones en sacos de 100 kg** dentro del CSV: se divide
el precio publicado por la equivalencia de esa fecha (100 o 1), cotejada con el reporte.
No se infiere la unidad por magnitud ni se aplica una regla por año. Esta conversión física
no es escalado estadístico. No se interpreta el cambio saco/kg como un pico económico.
Las etiquetas S/ por kg de los gráficos usan esta evidencia y la confirmación del usuario.
El nombre canónico `precio_lima` se interpreta con este contrato de metadatos adjunto.

## Auditoría previa a transformar

Fechas interpretadas con `%d/%m/%Y`, nunca inferencia mes/día: existen días >12 y el
reporte respalda el orden. Los conteos de fechas ambiguas si se aislaran del contexto se
conservan en metadatos; no quedan fechas inválidas. Los valores vacíos siguen ausentes.

| fuente | inicio | fin | filas | fechas_unicas | duplicados_exactos | fechas_repetidas_no_identicas | fechas_faltantes_originales | dias_calendario | dias_sin_registro | precios_validos | discrepancias_csv_reporte | dias_sin_precio_valido |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lima | 2015-01-02 | 2026-10-24 | 4286 | 4286 | 0 | 0 | 0 | 4314 | 28 | 4286 | 0 | 28 |
| ayacucho | 2015-01-05 | 2026-10-16 | 1272 | 1272 | 0 | 0 | 0 | 4303 | 3031 | 1267 | 4 | 3036 |
| junin | 2015-01-05 | 2026-10-23 | 1408 | 1408 | 0 | 0 | 0 | 4310 | 2902 | 1402 | 0 | 2908 |
| huanuco | 2015-01-05 | 2026-10-23 | 1678 | 1678 | 0 | 0 | 0 | 4310 | 2632 | 1678 | 0 | 2632 |

Auditoría de **cada columna de precios original**, antes de conversión de unidades:

| fuente | columna | faltantes_originales | no_numericos | ceros | negativos | minimo_original | maximo_original |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lima | precio_prom | 0 | 0 | 0 | 0 | 0.4000 | 2.7000 |
| ayacucho | precio_prom_mayorista | 1 | 0 | 0 | 0 | 0.3000 | 6.0000 |
| ayacucho | precio_prom_minorista | 17 | 0 | 0 | 0 | 0.6000 | 7.2000 |
| junin | precio_prom_mayorista | 6 | 0 | 0 | 0 | 0.3500 | 217.5000 |
| junin | precio_prom_minorista | 20 | 0 | 0 | 0 | 0.6000 | 3.5700 |
| huanuco | precio_prom_mayorista | 0 | 0 | 0 | 0 | 0.3900 | 2.5300 |
| huanuco | precio_prom_minorista | 5 | 0 | 0 | 0 | 0.8000 | 3.5000 |

Duplicados exactamente iguales se eliminan por todas las columnas de origen, antes de
normalizar. No se encontraron en estos archivos. Una fecha repetida no idéntica detiene el
script para revisión, sin escoger la primera ni promediar. No hay cotizaciones múltiples
por fecha en los CSV ni en los reportes de respaldo.
Ceros/negativos se marcarían sospechosos y quedarían sin precio utilizable, con el original
conservado; en Lima no se crearían objetivos. No se encontraron ceros ni negativos.

Extremos: `extremos_descriptivos.csv` identifica valores fuera de 1.5 IQR por fuente,
**después de convertir a kg**. Sus límites usan todo el periodo únicamente como resumen
visual; no se usan para limpiar, imputar, seleccionar variables o tomar decisiones de modelado.
No se elimina ningún extremo ni se afirma que sea error o pico real sin verificación externa.
Conteos conservados: {"lima": 65, "ayacucho": 8, "junin": 4, "huanuco": 15}.

**Discrepancia de Ayacucho:** 2015-06-19 (0.61), 2024-02-19 (1.20),
2024-03-01 (1.25) y 2024-03-08 (1.25) tienen precio mayorista en CSV, pero precio,
unidad y equivalencia vacíos en HTML. No hay evidencia de cómo se obtuvieron esos valores.
Se preservan los originales en `ayacucho_detalle_trazable.csv`, con bandera
`discrepancia_csv_reporte=1`, y se dejan ausentes en `precio_ayacucho` sin atribuirles kg.
Esta cuarentena se basa en contradicciones documentales, no en resultados del test.
El único faltante mayorista original de Ayacucho sigue siendo un faltante distinto.

**Dato a revisar en Junín:** el 2024-04-03 ambos archivos publican precio 1.00 y el HTML
indica Saco normal, equivalencia 100 kg. La conversión trazable da 0.01 por kg, un extremo
inferior. Se conserva con esa unidad documentada y se señala para verificación en la fuente;
no se cambia a 1.00 por kg ni se decide que la unidad o el precio sean erróneos por conjetura.

## Cobertura e integración

Se hace **left join** sobre las fechas con precio Lima numérico y positivo; se conservan
los faltantes regionales y `ausente_ayacucho`, `ausente_junin`, `ausente_huanuco` (1=ausente).
`precios_canchan_diarios_alineados.csv` es una tabla de observaciones, no una cuadrícula
sin huecos. `cobertura_calendario_diario.csv` contiene todos los días entre el mínimo y
máximo de los CSV, con indicadores distintos de registro y de precio válido. Ningún hueco
recibe precios ficticios. Los gráficos interrumpen las líneas ante días ausentes.

| fuente | observaciones_lima | disponibles | faltantes | cobertura_pct |
| --- | --- | --- | --- | --- |
| lima | 4286 | 4286 | 0 | 100.0000 |
| ayacucho | 4286 | 1257 | 3029 | 29.3280 |
| junin | 4286 | 1392 | 2894 | 32.4778 |
| huanuco | 4286 | 1669 | 2617 | 38.9407 |

El intervalo común de los cuatro CSV es 2015-01-05 a 2026-10-16:
recortarlo dejaría 4275 observaciones Lima y perdería 11.
Exigir casos completos (inner join más eliminación de faltantes) dejaría solo 976
y perdería **3310**. Ninguna de estas restricciones se aplica.
La cobertura por día de semana está en `cobertura_dia_semana.csv` (lunes=0).
Las regiones muestran publicaciones intermitentes, predominantemente lunes/miércoles/viernes;
Lima incluye sábados y domingos. El calendario oficial de publicación no fue aportado:
“día sin registro” describe ausencia, **no prueba un error**, incluso en fines de semana.
No se cambia a frecuencia semanal o mensual.

## Calendario determinista y feriados

Se agregan `dia_semana` (lunes=0), `mes` (1–12), `dia_del_anio` (1–366), `es_feriado`
(0/1) y `nombre_feriado` (vacío si no aplica). holidays **0.107**, país PE,
idioma es, categoría PUBLIC, `observed=False`, para todos los años presentes.
La librería ya estaba instalada; no fue necesario instalar paquetes.
[Documentación de holidays](https://holidays.readthedocs.io/en/main/) distingue categorías;
Perú solo ofrece PUBLIC y no subdivisiones. No se asume cobertura de días no laborables
compensables, decretos extraordinarios ni festividades locales, ni que feriado implique cierre.
Se inspeccionó la implementación local de Perú y se verificaron mediante aserciones las
reglas históricas: 6 de agosto y 9 de diciembre desde 2022, 23 de julio desde 2023,
7 de junio desde 2024. La librería también incluye Domingo de Resurrección; se conserva su
clasificación sin presentarla como una revisión legal independiente. No se garantiza la
exhaustividad histórica de la librería ni se fabrican fechas adicionales.

| anio | feriados_libreria |
| --- | --- |
| 2015 | 13 |
| 2016 | 13 |
| 2017 | 13 |
| 2018 | 13 |
| 2019 | 13 |
| 2020 | 13 |
| 2021 | 13 |
| 2022 | 15 |
| 2023 | 16 |
| 2024 | 17 |
| 2025 | 17 |
| 2026 | 17 |

Los años extremos pueden estar incompletos en las observaciones; esta tabla cuenta los
feriados que la librería genera para el año entero. `feriados_peru.csv` conserva el detalle.

## Separación cronológica 80/20

N = **4286** objetivos Lima válidos. `n_train = floor(0.80 * N)` usando aritmética
entera. La frontera es común para todas las columnas. Sin shuffle ni semilla aleatoria.
El porcentaje se calcula sobre observaciones válidas de Lima, **no sobre días calendario**.

| conjunto | filas | inicio | fin | proporcion |
| --- | --- | --- | --- | --- |
| train | 3428 | 2015-01-02 | 2024-06-18 | 0.7998 |
| test | 858 | 2024-06-19 | 2026-10-24 | 0.2002 |

Aserciones ejecutadas: fechas únicas y ascendentes; max(train) < min(test); conjuntos sin
fechas compartidas; tamaños suman N; columnas idénticas; ningún objetivo ausente; concatenar
train/test reconstruye exactamente la tabla. También se vuelven a leer los CSV exportados
y se comprueba la invariancia de los raw mediante SHA-256. El test se reserva para evaluación
final: los gráficos y tablas presentes son únicamente descriptivos.

![Lima: train/test](figures/lima_train_test.png)

![Regiones y cobertura](figures/regiones_cobertura.png)

## Próximos pasos y límites

La disponibilidad simultánea de las cotizaciones regionales **NO ha sido confirmada**.
La alineación del mismo día sirve para exploración. Antes de modelar se debe definir horizonte
y hora del pronóstico, comprobar tiempos de publicación y usar exclusivamente información
que ya estuviera disponible: nunca cotizaciones externas futuras. Diseñar después rezagos,
imputación y escalado solo con entrenamiento y disponibilidad temporal; acordar validación
interna dentro del entrenamiento. No hay modelos listos para entrenar en este avance.
Documentar establecimiento de Lima, moneda en fuente primaria, método de promedio y calendario
de publicación. No se incorporaron meteorología ni producción agrícola.

Versiones usadas: {"pandas": "3.0.6", "numpy": "2.5.4", "matplotlib": "3.11.2", "holidays": "0.107", "nbformat": "5.11.1", "nbclient": "0.11.0", "ipykernel": "7.4.0"}.
Comandos de reproducción en README.md. El notebook reutiliza funciones de src y muestra
explícitamente carga, auditoría, integración, calendario, descripción, separación y exportación.
