"""La longitud de historial limita información, sin cambiar objetivos."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from comparar_historiales import (
    cargar_train, seleccionar_filas, dividir_fold, entradas, elegir, HISTORIALES,
)
from modelar_xgboost import expandir_horizontes
from experimentar_xgboost_7d import FOLDS


class HistorialesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = cargar_train()
        cls.ejemplo = seleccionar_filas(cls.train, np.arange(len(cls.train['y'])) < 3)

    def test_180_reproduce_entradas_anteriores(self):
        nuevo = entradas(self.ejemplo, 180)
        anterior = expandir_horizontes(self.ejemplo, 'A')
        for i in range(3):
            np.testing.assert_array_equal(nuevo[i], anterior[i])
        self.assertEqual(nuevo[3], anterior[3])

    def test_no_usa_pasado_fuera_del_historial(self):
        for historial in HISTORIALES[:-1]:
            alterado = {k: v.copy() for k, v in self.ejemplo.items()}
            alterado['X_hist'][:, :-historial, :] = 9999.
            original = entradas(self.ejemplo, historial)
            cambiado = entradas(alterado, historial)
            np.testing.assert_array_equal(original[0], cambiado[0])

    def test_mismas_etiquetas_y_solo_lima_calendario(self):
        for historial in HISTORIALES:
            _, y, mascara, nombres = entradas(self.ejemplo, historial)
            np.testing.assert_array_equal(y, self.ejemplo['y'].ravel())
            np.testing.assert_array_equal(mascara, self.ejemplo['mascara_y'].ravel())
            self.assertFalse(any(r in n for n in nombres for r in ['junin', 'huanuco', 'ayacucho']))
            for nombre in nombres:
                if '_lag_' in nombre:
                    self.assertLessEqual(int(nombre.rsplit('_', 1)[1]), historial)

    def test_folds_sin_cruzar_cortes_ni_test(self):
        for corte, inicio, fin in FOLDS:
            train, val = dividir_fold(self.train, corte, inicio, fin)
            self.assertLess(train['fechas_objetivo'].max(), val['fechas_objetivo'].min())
            self.assertLessEqual(val['fechas_objetivo'].max(), np.datetime64('2024-06-18'))
            self.assertTrue((val['fechas_objetivo'][:, 0] >= np.datetime64(inicio)).all())
            self.assertTrue((val['fechas_objetivo'][:, -1] <= np.datetime64(fin)).all())

    def test_seleccion_completa_y_desempate(self):
        registros = [dict(historial_dias=h, fold=f, MAE=.1, RMSE=.2, MASE=1.,
                         arboles_elegidos=f*10, caracteristicas=10)
                     for h in HISTORIALES for f in range(1, 4)]
        tabla = pd.DataFrame(registros)
        _, elegido = elegir(tabla)
        self.assertEqual(elegido['historial_dias'], 7)
        self.assertEqual(elegido['n_estimators'], 20)
        with self.assertRaises(ValueError):
            elegir(tabla.iloc[:-1])
        with self.assertRaises(ValueError):
            entradas(self.ejemplo, 0)


if __name__ == '__main__':
    unittest.main()
