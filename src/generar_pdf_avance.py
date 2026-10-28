"""Informe PDF de avance a partir de resultados existentes; no reentrena modelos."""
from pathlib import Path
import json
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/presentacion'
NAVY, TEAL, ORANGE, GRAY = '#15324f', '#008979', '#d67832', '#748391'


def leer(ruta, **kwargs):
    return pd.read_csv(ROOT / ruta, **kwargs)


def num(valor, dec=4):
    return f'{float(valor):.{dec}f}'.replace('.', ',')


def fila(valores):
    return ' & '.join(str(v) for v in valores) + r' \\' + '\n'


def estilos():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.labelcolor': NAVY, 'text.color': NAVY, 'axes.titleweight': 'bold',
        'savefig.bbox': 'tight', 'pdf.fonttype': 42})


def graficos():
    estilos()
    diario = leer('data/interim/cobertura_calendario_diario.csv', parse_dates=['fecha'])
    cobertura = leer('data/interim/cobertura_sobre_lima.csv')
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.6), gridspec_kw={'width_ratios': [2.1, 1]},
                           constrained_layout=True)
    ax[0].plot(diario.fecha, diario.precio_lima, color=NAVY, linewidth=.8)
    ax[0].axvline(pd.Timestamp('2024-06-19'), color=ORANGE, linestyle='--', linewidth=1,
                  label='Inicio de prueba')
    ax[0].set(title='Precio observado de Lima', ylabel='S/ por kilogramo', xlabel='Año')
    ax[0].legend(fontsize=7, loc='upper left')
    etiquetas = ['Lima', 'Ayacucho', 'Junín', 'Huánuco']
    ax[1].barh(etiquetas, cobertura.cobertura_pct, color=[NAVY, TEAL, TEAL, TEAL])
    for i, v in enumerate(cobertura.cobertura_pct):
        ax[1].text(v+1.5, i, f'{v:.1f}%', va='center', fontsize=8)
    ax[1].set(xlim=(0, 122), title='Cobertura regional', xlabel='% de fechas de Lima')
    ax[1].invert_yaxis()
    fig.savefig(OUT / 'datos.pdf')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 1.55))
    ax.set(xlim=(0, 10), ylim=(0, 1.8))
    ax.axis('off')
    cajas = [(0, 3.2, 'HISTORIAL', 'D−7 … D−1', NAVY),
             (3.9, 1.5, 'PUENTE', 'D: sin etiqueta', GRAY),
             (6.1, 3.8, 'PRONÓSTICO EVALUADO', 'D+1 … D+7', TEAL)]
    for x, ancho, titulo, detalle, color in cajas:
        ax.add_patch(FancyBboxPatch((x, .55), ancho, .85, boxstyle='round,pad=0.05',
                                    facecolor=color, edgecolor='none'))
        ax.text(x+ancho/2, 1.1, titulo, color='white', ha='center', fontsize=9, weight='bold')
        ax.text(x+ancho/2, .78, detalle, color='white', ha='center', fontsize=10)
    for a, b in [(3.3, 3.8), (5.5, 6.)]:
        ax.annotate('', xy=(b, .98), xytext=(a, .98), arrowprops=dict(arrowstyle='->', color=NAVY))
    ax.text(5, .15, 'Emisión al cierre de D · Solo calendario conocido en el futuro', ha='center', fontsize=9)
    fig.savefig(OUT / 'esquema.pdf')
    plt.close(fig)

    ref = leer('reports/historiales_7d/persistencia_cv.csv', dtype={'horizonte': str})
    xgb = leer('reports/historiales_7d/metricas_por_horizonte.csv', dtype={'horizonte': str})
    nf = leer('reports/nbeatsx_7d/metricas_por_horizonte.csv', dtype={'horizonte': str})
    resultados = leer('reports/nbeatsx_7d/resultados_folds_semillas.csv')
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.9), constrained_layout=True)
    series = [
        (ref, 'Último precio', GRAY),
        (xgb.loc[xgb.historial_dias.eq(7)], 'XGBoost A', ORANGE),
        (nf.loc[nf.grupo.eq('A')], 'NBEATSx A', NAVY),
        (nf.loc[nf.grupo.eq('B')], 'NBEATSx B', TEAL)]
    for tabla, nombre, color in series:
        por_h = tabla.loc[tabla.horizonte.ne('todos')].groupby('horizonte').MAE.mean()
        ax[0].plot(por_h.index.astype(int), por_h, marker='o', ms=3, label=nombre, color=color)
    ax[0].set(title='Error por horizonte de validación', xlabel='Días desde D', ylabel='MAE (S/kg)',
               xticks=range(1, 8), ylim=(0, .15))
    ax[0].legend(fontsize=7)
    ejes = np.arange(3)
    base = ref.loc[ref.horizonte.eq('todos')].sort_values('fold')
    ax[1].bar(ejes-.15, base.MAE, width=.3, color=GRAY, label='Último precio')
    por_fold = resultados.loc[resultados.grupo.eq('B')].groupby('fold').MAE.mean()
    ax[1].bar(ejes+.15, por_fold, width=.3, color=TEAL, label='NBEATSx B')
    ax[1].set(title='La mejora varía entre periodos', xlabel='Periodo de validación', ylabel='MAE (S/kg)',
               xticks=ejes, xticklabels=['1', '2', '3'], ylim=(0, .13))
    ax[1].legend(fontsize=7)
    fig.savefig(OUT / 'resultados.pdf')
    plt.close(fig)


def crear_tex():
    nf = leer('reports/nbeatsx_7d/resumen_cv.csv').set_index('grupo')
    hist = leer('reports/historiales_7d/resumen_cv.csv').set_index('historial_dias')
    ref = leer('reports/historiales_7d/persistencia_cv.csv', dtype={'horizonte': str})
    ref = ref.loc[ref.horizonte.eq('todos')][['MAE', 'RMSE', 'MASE']].mean()
    knn = leer('data/processed/knn_90d/seleccion_k.csv').groupby('k').mae.mean()
    minmax = leer('reports/xgboost_7d/resumen_cv.csv')
    cfg = json.loads((ROOT / 'reports/nbeatsx_7d/configuracion.json').read_text())
    t90 = leer('reports/xgboost_90d/metricas.csv', dtype={'horizonte': str})
    t7 = leer('reports/xgboost_7d/metricas_test.csv', dtype={'horizonte': str})
    mejoras = dict(ref=100*(1-nf.loc['B', 'MAE_cv']/ref.MAE),
        xgb=100*(1-nf.loc['B', 'MAE_cv']/hist.loc[7, 'MAE_cv']),
        regiones=100*(1-nf.loc['B', 'MAE_cv']/nf.loc['A', 'MAE_cv']),
        historial=100*(1-hist.loc[7, 'MAE_cv']/hist.loc[180, 'MAE_cv']))
    tabla_resultados = fila(['Último precio conocido', num(ref.MAE), num(ref.RMSE), num(ref.MASE)])
    tabla_resultados += fila(['XGBoost A (historial 7)', num(hist.loc[7, 'MAE_cv']),
                             num(hist.loc[7, 'RMSE_cv']), num(hist.loc[7, 'MASE_cv'])])
    for g in ['A', 'B']:
        tabla_resultados += fila([f'NBEATSx {g} (3 semillas)', num(nf.loc[g, 'MAE_cv']),
                                  num(nf.loc[g, 'RMSE_cv']), num(nf.loc[g, 'MASE_cv'])])
    tabla_hist = ''.join(fila([h, num(hist.loc[h, 'MAE_cv'], 6),
                               int(hist.loc[h, 'arboles_mediana'])]) for h in hist.index)
    tabla_knn = ''.join(fila([k, num(v, 4)]) for k, v in knn.items())
    tabla_legacy = ''
    for h, tabla in [(90, t90), (7, t7)]:
        for modelo, nombre in [('persistencia', 'Último precio'), ('XGBoost_A', 'XGBoost A'),
                               ('XGBoost_B', 'XGBoost B')]:
            sel = tabla.loc[tabla.segmento.eq('test') & tabla.modelo.eq(modelo)]
            global_ = sel.loc[sel.horizonte.eq('todos'), 'MAE'].iloc[0]
            ultimo = sel.loc[sel.horizonte.eq(str(h)), 'MAE'].iloc[0]
            tabla_legacy += fila([h, nombre, num(global_), num(ultimo)])
    ens = leer('reports/nbeatsx_7d/metricas_ensamble.csv', dtype={'horizonte': str})
    ens = ens.loc[ens.horizonte.eq('todos')].groupby('modelo').MAE.mean()
    tabla_ens = ''.join(fila([g, num(nf.loc[g, 'MAE_cv'], 6),
                              num(ens.loc[f'NBEATSx_{g}_ensamble'], 6)]) for g in ['A', 'B'])
    raw = r'''\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[spanish,es-tabla]{babel}
\usepackage[margin=16mm,top=14mm,bottom=15mm]{geometry}
\usepackage{graphicx,booktabs,tabularx,array,xcolor,hyperref}
\definecolor{navy}{HTML}{15324F}
\definecolor{teal}{HTML}{008979}
\definecolor{light}{HTML}{EDF4F6}
\hypersetup{colorlinks=true,urlcolor=teal,linkcolor=teal,
pdftitle={Avance: predicción diaria del precio de papa Canchán},pdfauthor={Proyecto Canchán}}
\renewcommand{\familydefault}{\sfdefault}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\renewcommand{\arraystretch}{1.15}
\setlength{\tabcolsep}{5pt}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\newcommand{\encabezado}[2]{{\small\color{teal}INFORME DE AVANCE · 28 OCTUBRE 2026}\par
{\Large\bfseries\color{navy}#1}\par{\small #2}\par\vspace{2pt}\hrule\vspace{5pt}}
\newcommand{\subtitulo}[1]{\vspace{3pt}{\normalsize\bfseries\color{navy}#1}\par}
\newcommand{\clave}[1]{\vspace{3pt}\colorbox{light}{\parbox{\dimexpr\linewidth-2\fboxsep}{#1}}\vspace{3pt}}
\begin{document}
\encabezado{Predicción diaria del precio de papa Canchán}{1 · Objetivo, fuentes y calidad de los datos}

\textbf{Objetivo.} Evaluar si los precios de Ayacucho, Junín y Huánuco mejoran el pronóstico
del precio promedio mayorista de Canchán en Lima Metropolitana, frente a su propio historial
y calendario. Unidad de trabajo: \textbf{soles por kilogramo (S/kg)}.

\clave{\textbf{Alcance actual:} un precio para cada uno de los próximos \textbf{siete días}.
Se estudiaron XGBoost y NBEATSx; el componente meteorológico y GRU siguen pendientes.}

\includegraphics[width=\linewidth]{datos.pdf}

\subtitulo{Fuentes integradas y cobertura original}
\begin{tabularx}{\linewidth}{LrrL}
\toprule Serie & Filas CSV & Disponibles* & Observación principal\\\midrule
Lima & 4.286 & 4.286 (100\%) & 2015-01-02 a 2026-10-24; 28 días sin registro.\\
Ayacucho & 1.272 & 1.257 (29,33\%) & Cuatro discrepancias CSV/HTML en cuarentena.\\
Junín & 1.408 & 1.392 (32,48\%) & 571 cotizaciones en sacos de 100 kg convertidas a kg.\\
Huánuco & 1.678 & 1.669 (38,94\%) & Publicación intermitente.\\\bottomrule
\end{tabularx}
{\footnotesize *Disponibilidad sobre las 4.286 fechas con precio válido de Lima; no sobre todos los días calendario.}

\subtitulo{Preparación realizada}
Auditoría de fechas día/mes/año, duplicados, faltantes, ceros y negativos; selección de precios
mayoristas; cotejo con respaldos HTML con extensión .xls. No se encontraron duplicados,
ceros ni negativos. Se preservaron originales, trazabilidad por fecha y hashes SHA-256.

\textbf{Junín:} precio por kg = precio por saco / 100; por ejemplo, S/ 115 pasa a S/ 1,15/kg.
El registro de 2024-04-03 mantiene S/ 0,01/kg según el respaldo; requiere verificación.
Los extremos se señalaron, sin eliminarlos automáticamente.

\textbf{Integración:} left join sobre Lima, calendario diario regular y máscaras de ausencia,
observación e imputación. Se conservaron las cotizaciones auditadas en días sin registro
Lima; ningún objetivo ausente se convirtió en un precio artificial.

\newpage
\encabezado{Metodología y decisiones de preprocesamiento}{2 · Separación temporal, KNN y selección del historial}

\textbf{Separación cronológica original:} 3.428 observaciones de entrenamiento
(2015-01-02 a 2024-06-18) y 858 de prueba (2024-06-19 a 2026-10-24).
Es un 80/20 de observaciones válidas de Lima; sin mezcla aleatoria.

\includegraphics[width=\linewidth]{esquema.pdf}
\textbf{Información disponible:} emisión al cierre de D, precios hasta D$-$1 y calendario futuro
(día de semana, mes, día del año y feriados). El horario real de publicación sigue pendiente.
En NBEATSx se generan ocho pasos internos: D se descarta y se evalúan D+1 a D+7.

\subtitulo{Validación temporal dentro de entrenamiento}
\begin{tabularx}{\linewidth}{rLLL}
\toprule Periodo & Fin de entrenamiento & Inicio de validación & Fin de validación\\\midrule
1 & 2022-07-31 & 2022-08-01 & 2023-03-31\\
2 & 2023-03-31 & 2023-04-01 & 2023-11-30\\
3 & 2023-11-30 & 2023-12-01 & 2024-06-18\\\bottomrule
\end{tabularx}
Los siete objetivos de cada ventana quedan íntegramente en su segmento. Entrenamiento
expansivo; mismos orígenes y máscaras entre candidatos. Se promedian los periodos con igual peso.

\subtitulo{Imputación KNN de precios regionales}
Vecinos similares según los otros precios disponibles; distancia euclídea ajustada por componentes
comunes, promedio uniforme y donantes originales anteriores a cada fila. En validación se congelan
al corte de entrenamiento. Sin vecinos comparables se mantiene el faltante. Se oculta reproduciblemente
10\% observado por región para comprobar reconstrucción; nunca se imputa el objetivo para evaluar.

\begin{minipage}[t]{.40\linewidth}
\textbf{Selección inicial de k}\par
\begin{tabular}{rr}\toprule k & MAE regional medio\\\midrule
@@KNN@@\bottomrule\end{tabular}
\par{\footnotesize S/kg; media de tres regiones. Se eligió k=10. Este error es de reconstrucción,
no de pronóstico de Lima.}
\end{minipage}\hfill
\begin{minipage}[t]{.56\linewidth}
\textbf{Min--Max antes de KNN}\par
Para XGBoost B, profundidad 3, el MAE medio de los tres periodos fue
\textbf{@@RAW@@} sin escalado y \textbf{@@SCALED@@} con Min--Max.
Se mantuvo \textbf{sin escalado}; XGBoost tampoco se normalizó.
Los rangos de la comparación se ajustaron solo con pasado, sin datos de validación/prueba.
\end{minipage}

\subtitulo{Longitud del historial: siete días de pronóstico en todos los casos}
\begin{tabularx}{\linewidth}{rrrL}
\toprule Historial & MAE de validación & Árboles finales & Lectura\\\midrule
@@HIST@@\bottomrule
\end{tabularx}
{\footnotesize MAE en S/kg. Los primeros 180 días son contexto común para igualar ejemplos.
Siete días reduce el MAE un @@HISTMEJORA@@\% frente a 180, casi empatado con 60.
Historial no significa entrenar solo con esos días: se generan ventanas a lo largo de los años.}

\newpage
\encabezado{Configuraciones de los modelos}{3 · Parámetros candidatos y configuración ejecutada}

\textbf{Entradas A:} historial de Lima y calendario. \textbf{Entradas B:} A más precios regionales
históricos y sus indicadores. Ningún modelo recibe precios regionales futuros observados.
El artículo semilla orienta la metodología; sus parámetros no se asumen óptimos para esta serie diaria.

{\small\begin{tabularx}{\linewidth}{p{3.5cm}LL}
\toprule Parámetro & XGBoost & NBEATSx oficial\\\midrule
Implementación & XGBRegressor 3.4.1, árboles hist CPU. & NeuralForecast 3.3.0; bucle PyTorch explícito sobre ventanas auditadas.\\
Salida & Un modelo por grupo, horizonte como entrada; siete predicciones directas. & Siete precios evaluados; h interno 8 y paso D descartado.\\
Historial final & 7 días; se compararon 7/14/30/60/180. & 7 días, fijados del avance previo.\\
Características & 17 para A con historial 7: rezagos, resúmenes y calendario del objetivo. & Precio Lima; máscara histórica; calendario pasado/futuro; B añade 12 canales regionales.\\
Complejidad & Profundidades candidatas 3 y 5; se eligió 3. & Stacks identity/exogenous; bloques [2,1]; mlp\_units = [[64,64], [64,64]].\\
Máximo de entrenamiento & 800 árboles candidatos. & 600 pasos de actualización, no épocas.\\
Activación/dropout & No aplica. & ReLU; dropout 0,1.\\
Pérdida & Error cuadrático; selección por MAE. & MAE en S/kg con máscara de objetivos.\\
Optimizador / tasa & Boosting; learning rate 0,05. & Adam; learning rate 0,001.\\
Regularización & subsample 0,8; colsample 0,8; lambda 1; max bin 128. & Weight decay 0,0001; norma máxima del gradiente 1.\\
Batch & No aplica. & 128 ventanas muestreadas por actualización.\\
Parada temprana & 40 iteraciones sin mejora del MAE. & Validar cada 25 pasos; paciencia 6 verificaciones sin mejora.\\
Semillas & 20261028. & 20261028, 20261029 y 20261030.\\
Escalado & Sin normalización. & Media/std de Lima por ventana; std mínima 0,05 S/kg; calendario por constantes.\\
Refit final A/B & A con historial 7: 64 árboles. Experimento previo de historial 180: A 70 / B 90. & Mediana de checkpoints: A 225 pasos / B 50; tres modelos finales por grupo.\\
Procesamiento & 6 hilos CPU. & 2 hilos CPU; PyTorch 2.14.1+cpu.\\\bottomrule
\end{tabularx}}

\subtitulo{Máscaras, normalización y guardado}
En las redes, los faltantes de entrada se representan con cero neutro normalizado y máscaras;
no se modifican las observaciones originales. Si no hay Lima en la ventana, centro 0/escala 1
y máscara cero. Hay 15 ventanas de entrenamiento de ese tipo por fold; ninguna en validación.
Los objetivos ausentes se excluyen de pérdida y métricas.

La implementación construye por bloque una proyección inicial a 64 unidades, dos transiciones
64 a 64 y una salida. NBEATSx usa 41.830 parámetros en A y 57.958 en B. Se realizaron \textbf{18 entrenamientos de
validación y seis refits finales}; no se eligió la mejor semilla. Los modelos se guardaron y
recargaron para comprobar que conservan sus predicciones.

\newpage
\encabezado{Resultados principales: validación}{4 · Comparación sobre las mismas fechas y objetivos}

\clave{\textbf{Resultado principal:} NBEATSx B obtuvo el menor MAE medio entre los modelos
individuales evaluados, con una ventaja de \textbf{@@MEJORA@@\%} frente al último precio conocido.
La diferencia es pequeña y corresponde a validación exploratoria.}

\begin{tabularx}{\linewidth}{Lrrr}
\toprule Método & MAE & RMSE & MASE\\\midrule
@@RESULTADOS@@\bottomrule
\end{tabularx}
{\footnotesize MAE/RMSE en S/kg. XGBoost: media de tres folds, semilla fija. NBEATSx:
media de tres folds y tres semillas. Los presupuestos de ajuste y las arquitecturas no son iguales.}

\includegraphics[width=\linewidth]{resultados.pdf}

\subtitulo{Cómo interpretar las métricas}
\textbf{Referencia simple:} repite el último precio observado para los siete días, sin entrenamiento;
si el último fue S/ 1,50/kg, pronostica S/ 1,50/kg cada día. Sirve para exigir una mejora al modelo.

\textbf{MAE:} error absoluto promedio; 0,0810 S/kg equivale aproximadamente a
\textbf{8,10 céntimos/kg}, no al error exacto de cada pronóstico.
\textbf{RMSE:} penaliza más los errores grandes. \textbf{MASE:} escala el MAE usando
el error estacional de siete días calculado con pares observados de train de cada fold.
No debe confundirse su denominador con el último precio conocido de la tabla.
Menor es mejor en las tres métricas. No se usa matriz de confusión porque se predice un número.

\subtitulo{Hallazgos que sí permite defender este avance}
NBEATSx B reduce el MAE un \textbf{@@XGBMEJORA@@\%} respecto a XGBoost A, pero esa comparación
incluye también la incorporación de regiones. Con las mismas entradas A, NBEATSx mejora
aproximadamente 16,3\% frente a XGBoost. Añadir regiones a NBEATSx reduce el MAE un
\textbf{@@REGIONES@@\%} adicional. Su beneficio no es uniforme: en el tercer periodo B no supera a persistencia.

\textbf{Variación entre semillas:} desviación de sus MAE temporales medios: A = @@STDA@@;
B = @@STDB@@ S/kg. No representa un intervalo de confianza ni incertidumbre futura.
Los tres periodos acumulan 4.676 pares observados origen--horizonte por modelo/semilla;
hay fechas repetidas entre ventanas superpuestas, por lo que no son observaciones independientes.

\newpage
\encabezado{Experimentos previos, alcance y pendientes}{5 · Evidencia completa sin mezclar validación y prueba}

\subtitulo{Prueba ya consultada en los experimentos iniciales de XGBoost}
\begin{tabularx}{\linewidth}{rLrr}
\toprule Horizonte & Método & MAE medio en prueba & MAE del último día\\\midrule
@@LEGACY@@\bottomrule
\end{tabularx}
{\footnotesize Experimentos con historial de 180 días. ``Último día'' significa día 90 o día 7,
respectivamente. El test conserva el corte de 2024-06-19. Las ventanas generan 769 orígenes
a 90 días y 852 a siete días; cambian los objetivos y no deben compararse sus promedios como
si fueran la misma tarea. Estos valores no son los de validación de la página anterior.}
{\footnotesize Refit inicial a 90 días: profundidad 3 y 44 árboles (A) / 70 (B).
Con siete días e historial 180: profundidad 3 y 70 (A) / 90 (B).}

\subtitulo{Promedio de redes: resultado auxiliar separado}
\begin{tabularx}{\linewidth}{Lrr}
\toprule Grupo NBEATSx & Media de MAE individuales & MAE del ensamble\\\midrule
@@ENSAMBLE@@\bottomrule
\end{tabularx}
{\footnotesize Validación, S/kg. El ensamble promedia las tres predicciones por fold; no equivale a
elegir la mejor semilla ni a promediar sus errores. Se reporta aparte del resultado principal.}

\subtitulo{Límites y próximos pasos}
\textbf{Evaluación independiente pendiente.} El test ya se examinó con XGBoost y motivó
revisar el horizonte y el preprocesamiento. Los ajustes posteriores y NBEATSx se compararon solo en
validación; \textbf{no se volvió a evaluar test}. La selección del historial y los checkpoints usa
estos mismos folds, por lo que la mejora no prueba superioridad general de deep learning ni causalidad.

\textbf{Datos y fuentes.} Verificar horarios de publicación, establecimiento/metodología del
promedio de Lima y fuente primaria con URL. SISAP/MIDAGRI fue indicado por el usuario,
pero la atribución institucional no quedó acreditada independientemente en los archivos auditados.
Resolver incidencias de Ayacucho/Junín y mantener visible la cobertura regional escasa.

\textbf{Pendiente del estudio completo.} Seleccionar zonas productoras y descargar precipitación y
temperatura (\mbox{NASA POWER} propuesta), comparar aporte meteorológico y evaluar GRU si se continúa.
No se demostraron rentabilidad, recomendaciones de siembra ni una aplicación operativa.

\subtitulo{Entregables y reproducibilidad}
Seis notebooks ejecutados: 01 auditoría; 02 KNN/ventanas a 90 días; 03 XGBoost inicial;
04 horizonte siete días/Min--Max; 05 longitud de historial; 06 NBEATSx. Código en \texttt{src},
configuraciones JSON, modelos, auditorías, predicciones y gráficos conservados.
\textbf{27 pruebas de código aprobadas}; no son una medida de precisión predictiva.
Versiones: pandas 3.0.6, NumPy 2.5.4, holidays 0.107, XGBoost 3.4.1, NeuralForecast 3.3.0,
PyTorch 2.14.1+cpu, Lightning 2.6.6. Fuentes y resultados previos se verifican por SHA-256.

{\footnotesize\textbf{Referencias de metodología:} Nayak et al. (2024),
\href{https://doi.org/10.1038/s41598-024-68040-3}{Scientific Reports, doi:10.1038/s41598-024-68040-3}.
Implementación: \href{https://nixtlaverse.nixtla.io/neuralforecast/models.nbeatsx.html}{NBEATSx oficial}.
\textbf{Evidencia del informe:} tablas de \texttt{reports/nbeatsx\_7d}, \texttt{historiales\_7d},
\texttt{xgboost\_7d}, \texttt{xgboost\_90d} y auditorías de \texttt{data/interim}.}
\end{document}
'''
    histfilas = ''
    for h in hist.index:
        lectura = 'Menor MAE; casi empatado con 60.' if h == 7 else ('Configuración inicial.' if h == 180 else '')
        histfilas += fila([h, num(hist.loc[h, 'MAE_cv'], 6), int(hist.loc[h, 'arboles_mediana']), lectura])
    sustituciones = {'KNN': tabla_knn, 'HIST': histfilas, 'RESULTADOS': tabla_resultados,
        'LEGACY': tabla_legacy, 'ENSAMBLE': tabla_ens,
        'RAW': num(minmax.loc[minmax.variante.eq('B_sin_escalado') & minmax.max_depth.eq(3), 'mae_medio'].iloc[0], 4),
        'SCALED': num(minmax.loc[minmax.variante.eq('B_minmax') & minmax.max_depth.eq(3), 'mae_medio'].iloc[0], 4),
        'MEJORA': num(mejoras['ref'], 2), 'XGBMEJORA': num(mejoras['xgb'], 1),
        'HISTMEJORA': num(mejoras['historial'], 2),
        'REGIONES': num(mejoras['regiones'], 2), 'STDA': num(nf.loc['A', 'std_entre_semillas'], 6),
        'STDB': num(nf.loc['B', 'std_entre_semillas'], 6)}
    for k, v in sustituciones.items():
        raw = raw.replace(f'@@{k}@@', v)
    assert '@@' not in raw
    return raw


def ejecutar():
    OUT.mkdir(parents=True, exist_ok=True)
    graficos()
    (OUT / 'avance_canchan.tex').write_text(crear_tex())
    for _ in range(2):
        resultado = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error',
            '-no-shell-escape', 'avance_canchan.tex'], cwd=OUT, capture_output=True,
            text=True, encoding='utf-8', errors='replace')
        if resultado.returncode:
            raise RuntimeError(resultado.stdout[-6000:])
    print(OUT / 'avance_canchan.pdf')


if __name__ == '__main__':
    ejecutar()
