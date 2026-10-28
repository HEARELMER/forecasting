"""Escalas temporales, ventanas semanales y selección sin test."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from preprocesamiento_knn import PRECIOS, cargar_diario, imputar_knn, construir_ventanas
from experimentar_xgboost_7d import decidir, ingenuo_semanal, FOLDS
from modelar_xgboost import expandir_horizontes


def ejemplo():
    df = pd.DataFrame([[1., 10., 1., 1.], [11., 20., 1001., 1.],
                       [2., np.nan, 801., 1.], [5., 30., 500., 1.]], columns=PRECIOS)
    df.insert(0, 'fecha', pd.date_range('2020-01-01', periods=len(df)))
    return df


class Experimento7dTest(unittest.TestCase):
    def test_minmax_cambia_vecinos_pero_conserva_soles(self):
        df = ejemplo()
        bruto, _ = imputar_knn(df, 1, '2020-01-02')
        normalizado, audit = imputar_knn(df, 1, '2020-01-02', normalizar=True)
        self.assertEqual(bruto.loc[2, 'precio_ayacucho'], 20.)
        self.assertEqual(normalizado.loc[2, 'precio_ayacucho'], 10.)
        np.testing.assert_array_equal(normalizado.loc[[0, 1, 3], PRECIOS], df.loc[[0, 1, 3], PRECIOS])
        self.assertTrue(audit.fecha_fin_ajuste_escala.eq('2020-01-02').all())

    def test_escala_no_usa_futuro_y_queda_congelada(self):
        for corte in ['2020-01-02', '2020-01-04']:
            df = ejemplo()
            primero, audit = imputar_knn(df, 1, corte, normalizar=True)
            df.loc[3, PRECIOS] = 1e9
            segundo, audit2 = imputar_knn(df, 1, corte, normalizar=True)
            self.assertEqual(primero.loc[2, 'precio_ayacucho'], segundo.loc[2, 'precio_ayacucho'])
            pd.testing.assert_frame_equal(audit, audit2)

    def test_ventanas_siete_dias_y_expansion(self):
        diario, limites = cargar_diario()
        preparado, _ = imputar_knn(diario.iloc[:500], 3, '2016-01-01')
        ventanas = construir_ventanas(preparado, '2015-08-01', '2016-01-01', horizonte=7)
        self.assertEqual(ventanas['y'].shape[1], 7)
        self.assertEqual(ventanas['X_hist'].shape[1], 180)
        self.assertTrue((ventanas['fechas_objetivo'][:, -1]
                         == ventanas['fecha_emision'] + np.timedelta64(7, 'D')).all())
        self.assertTrue((ventanas['fechas_objetivo'] <= np.datetime64('2016-01-01')).all())
        x, y, mascara, nombres = expandir_horizontes(ventanas, 'B')
        self.assertEqual(len(x), len(ventanas['y']) * 7)
        np.testing.assert_array_equal(x[:7, nombres.index('horizonte_dias')], np.arange(1, 8))
        np.testing.assert_array_equal(mascara, np.isfinite(y))
        with self.assertRaises(ValueError):
            construir_ventanas(preparado, '2015-08-01', '2016-01-01', horizonte=0)

    def test_semanal_no_usa_precio_de_d(self):
        x = np.arange(180, dtype=np.float32).reshape(1, 180, 1)
        datos = dict(X_hist=x, nombres_hist=np.array(['precio_lima']), y=np.zeros((1, 7)))
        pred = ingenuo_semanal(datos)
        np.testing.assert_array_equal(pred[0], [174, 175, 176, 177, 178, 179, 173])

    def test_seleccion_exige_tres_folds(self):
        filas = []
        for fold in range(1, 4):
            for variante, norm, error in [('A', False, .2), ('B_sin_escalado', False, .3),
                                          ('B_minmax', True, .1)]:
                filas.append(dict(fold=fold, variante=variante, normalizado=norm,
                    max_depth=3, mae_validacion=error, arboles_elegidos=fold * 10))
        tabla = pd.DataFrame(filas)
        _, elegido = decidir(tabla)
        self.assertTrue(elegido['B']['normalizado'])
        self.assertEqual(elegido['B']['n_estimators'], 20)
        self.assertTrue(all(fin <= '2024-06-18' for _, _, fin in FOLDS))
        with self.assertRaises(ValueError):
            decidir(tabla.iloc[:-1])


if __name__ == '__main__':
    unittest.main()
