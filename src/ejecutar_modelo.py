"""Entrena un modelo con la configuración de configs/modelado.json y guarda predicciones y ajustes (igual que los notebooks 04-08)."""
import importlib
import sys
import time

import metricas as me

MODELOS = {'arimax': 'modelo_arimax', 'xgboost': 'modelo_xgboost', 'nbeatsx': 'modelo_nbeatsx', 'xgboost_dedicado': 'modelo_xgboost_dedicado'}

if __name__ == '__main__':
    nombre = sys.argv[1]
    t0 = time.time()
    pred, ajustes = importlib.import_module(MODELOS[nombre]).correr()
    me.guardar(pred, ajustes, nombre)
    print(f'{nombre} listo en {(time.time() - t0) / 60:.1f} min', flush=True)
