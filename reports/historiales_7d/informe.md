# Comparación de historiales: XGBoost Lima y calendario

## Qué se comparó

Historiales de 7, 14, 30, 60 y 180 días para pronosticar siete precios diarios D+1…D+7,
con precios hasta D−1. Solo Lima/calendario, sin regiones ni imputación del objetivo.
La publicación hasta D−1 sigue siendo un supuesto pendiente de verificación.
Tres validaciones expansivas dentro de train, sin volver a evaluar test.
Se mantienen iguales orígenes, etiquetas y máscaras para todos los candidatos: no se añaden
ejemplos anteriores solo porque un historial más corto permita construirlos.

Se restringen los rezagos al historial elegido y los resúmenes a ventanas que no lo superen;
se añade un resumen del historial completo. Con 180 días se reproduce exactamente la
representación y configuración A anterior. La profundidad se mantiene en 3 para aislar
el efecto del historial. Hasta 800 árboles y parada temprana con paciencia 40, MAE de validación.

## Resultados de validación

| historial_dias | MAE_cv | RMSE_cv | MASE_cv | MAE_std | folds | arboles_mediana | caracteristicas | mejora_frente_persistencia_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | 0.097791 | 0.134324 | 1.088126 | 0.051125 | 3 | 64.0 | 17 | -18.663061 |
| 14 | 0.098364 | 0.134188 | 1.094488 | 0.051433 | 3 | 65.0 | 22 | -19.357908 |
| 30 | 0.098034 | 0.13571 | 1.090654 | 0.050373 | 3 | 69.0 | 23 | -18.957202 |
| 60 | 0.097797 | 0.135791 | 1.08842 | 0.052669 | 3 | 65.0 | 28 | -18.669658 |
| 180 | 0.101139 | 0.140389 | 1.126024 | 0.056361 | 3 | 70.0 | 34 | -22.724953 |

Persistencia: MAE medio **0.082411 S/kg**. Mejora porcentual positiva indica
menor error que persistencia; negativa indica mayor error. Se promedian los tres folds
con igual peso. MAE_std describe dispersión entre periodos, no un intervalo de confianza.
MAE/RMSE en S/kg; MASE con denominador estacional de siete días del entrenamiento de cada fold.

Configuración seleccionada: **{"historial_dias": 7, "n_estimators": 64, "max_depth": 3}**. La elección usa únicamente validación;
su error es de selección y no una estimación nueva e independiente.

![Comparación de historiales](comparacion.png)

## Artefactos y límites

Se guardan predicciones/curvas/modelos por fold y métricas por horizonte. El modelo elegido
se reajusta con todo train, con mediana de árboles elegidos en CV, y se conserva con sus columnas.
**No se calcularon nuevas métricas ni predicciones de test.** Ese periodo ya había sido
examinado y esta búsqueda es exploratoria. No garantiza que el historial elegido mejore
fuera de estos periodos. Los errores agregan pares origen–horizonte superpuestos.

Los ejemplos de entrenamiento siguen cubriendo años: historial es la información disponible
en cada ejemplo, no el número total de días usados para entrenar. Los NaN del historial
permanecen para el manejo nativo de XGBoost y las etiquetas ausentes se excluyen.
Los originales y resultados previos se verifican por SHA-256 y se conservan intactos.
