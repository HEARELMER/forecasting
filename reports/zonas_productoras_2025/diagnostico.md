# Papa 2025: diagnóstico territorial y selección pendiente

Se analizaron exclusivamente **12,897 registros de 2025**, 286 distritos,
de Ayacucho, Huánuco y Junín en data/select/DATA_PERFIL_PRODUCTIVO/SISAGRI.csv.
El archivo actual contiene 113.374 registros (es la extracción previa de papa en esas regiones,
no el CSV nacional de 4.408.554 filas). UTF-8 con BOM, separador coma, 13 columnas.
Ubigeo leído como texto de seis dígitos; nombres normalizados sin tildes para filtrar.
No se modificó el original ni los experimentos de precios; esto no es entrada del modelo de precios.

| Departamento | Registros 2025 | Distritos | Distritos con 12 meses | Incompletos | Filas en claves repetidas |
|---|---:|---:|---:|---:|---:|
| AYACUCHO | 7875 | 114 | 22 | 92 | 7234 |
| HUANUCO | 2056 | 66 | 29 | 37 | 0 |
| JUNIN | 2966 | 106 | 43 | 63 | 0 |

## Por qué no se calcula el ranking anual ni el 70 %

Hay 2098 claves repetidas año–mes–ubigeo–código de producto,
que afectan 7234 filas. En 688
claves la producción difiere. Todas estas repeticiones aparecen en Ayacucho; no hay
filas idénticas completas. No se sumaron, eliminaron ni eligió una versión.
El CSV no trae identificadores de sector, subdivisión, corte o revisión para resolverlas.

Se consultaron los [lineamientos agrícolas SIEA](https://siea.midagri.gob.pe/portal/media/attachments/nosotros/lineamiento/ii_estadstica_agricola.pdf):
el contenido indexado describe información por sector estadístico y su consolidación distrital.
Eso hace plausible una subdivisión omitida, pero **no demuestra que estas filas sean sectores
aditivos**. Se requiere el diccionario/manual de esta exportación; el usuario indicó no tenerlo.
El [catálogo oficial de otro conjunto regional](https://www.datosabiertos.gob.pe/dataset/producci%C3%B3n-agr%C3%ADcola-2023-2024-en-la-regi%C3%B3n-de-cusco-geragri/resource/95bcd85c-30d5-432d-afb6)
contiene códigos semejantes, pero no resuelve esta unidad de registro.

También coexisten categorías papa total, color, mejorada y nativa. No se supone que sean
mutuamente excluyentes ni se suman categorías potencialmente solapadas. En Huánuco y
Junín no hay claves repetidas, pero esa relación entre categorías sigue sin acreditarse.
**La unidad de PRODUCCION no está confirmada para esta exportación**; no se etiqueta en
toneladas solo por semejanza con otros reportes. No se inventa una conversión.

Los tres departamentos tienen doce meses con registros, pero solo 94
de 286 distritos tienen producción informada en los doce meses (al menos
una categoría por mes, sin asegurar todas las categorías/sectores).
192 distritos tienen meses sin registro. Esa ausencia no se
interpreta como producción cero ni se imputa. El universo distrital conocido se limita
a distritos observados en este CSV en 2025; distritos nunca presentes no se pueden detectar
sin un padrón externo. La cobertura distrito–mes–categoría se conserva descriptivamente.

PRODUCCION contiene 0 vacíos explícitos,
0 problemas numéricos,
0 negativos y 8170 ceros explícitos.
Los ceros sí cuentan como informados. Los meses sin registro se enumeran aparte.
El diagnóstico de las otras cuatro variables está en calidad_numerica.csv.

## Entregables interpretables

- notebooks/identificacion_zonas_productoras_2025.ipynb: análisis ejecutado.
- analisis_2025/ranking_distritos_papa_2025.csv: inventario auditado de los 286
  distritos, **sin puestos, producción anual, participación ni acumulados**, todos pendientes;
  orden alfabético, no ranking de producción. Evita dar precisión aparente a totales no defendibles.
- produccion_por_categoria_descriptiva.csv: sumas solo dentro de una misma categoría y
  sin claves repetidas; con menos de 12 meses se llaman sumas parciales, nunca anuales.
  Una categoría de 12 meses no constituye papa total ni un denominador regional.
- claves_repetidas.csv y registros_conflictivos.csv: claves y filas originales con trazabilidad.
- cobertura_distrito_mes.csv, cobertura_distrito_producto_mes.csv, cobertura_departamento_mes.csv
  y diagnostico_departamentos.csv.
- catalogo_productos_2025.csv y coexistencia_categorias.csv: categorías a aclarar.

**No se crea zonas_seleccionadas_papa_2025.csv**, porque la selección no está justificada.
La tabla final del notebook conserva las ocho columnas solicitadas y está vacía, con estado
pendiente explicado. El gráfico de barras ordena por máximo de un registro individual,
**no por producción anual**: es un diagnóstico provisional sin suma de filas ambiguas y
no identifica de manera concluyente los principales productores. El mapa de cobertura muestra
cada distrito, sin inventar coordenadas. No se descarga clima ni se utilizan capitales o plazas.

## Criterio preparado, aún no aplicado

Umbral configurable 70 % por departamento: con datos resueltos, sumar los doce meses
sin solapamientos, ordenar producción anual descendente e incluir el distrito que cruza el umbral.
Se incluyen todos los empates en la producción de ese distrito; ubigeo ordena solo la presentación.
El 70 % es una decisión metodológica, no una exigencia del MIDAGRI. La función exige un ranking
validado y falla ante el actual pendiente. No se fija una cantidad de distritos ni se ajusta el umbral
para obtener un resultado. No se calculan porcentajes con denominadores no fiables.

**Papa total, no específicamente Canchán:** el producto agrupa papas mejoradas y nativas;
la mezcla de categorías requiere aclaración. La selección territorial se basaría exclusivamente
en 2025; usarla para obtener clima desde 2015 supone representatividad histórica que este análisis
no demuestra. Antes de seleccionar faltan documentación de granularidad, clasificación de cultivos,
unidades y cobertura completa. No se puede afirmar qué distritos acumulan el 70 % regional.

## Reproducir

```bash
MPLCONFIGDIR=/tmp/canchan-matplotlib .venv/bin/python src/identificar_zonas_productoras_2025.py
.venv/bin/python src/crear_notebook_zonas_2025.py
```

El segundo comando crea y ejecuta el notebook; su primera celda de análisis vuelve a ejecutar
el código auditado. No requiere red: las fuentes documentales consultadas y sus límites están
registrados en documentacion_consultada.json. Hash del origen y verificaciones guardados.
