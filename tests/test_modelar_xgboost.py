"""Verificación de entradas, etiquetas y métricas del modelo directo."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from modelar_xgboost import (
    cargar_ventanas, caracteristicas, expandir_horizontes,
    entrenar_candidato, metricas, persistencia,
)


class XGBoostTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original = cargar_ventanas('train_interno')
        cls.datos = {k: v[:3].copy() if k not in ['nombres_hist', 'nombres_futuro'] else v.copy()
                     for k, v in original.items()}

    def test_salida_directa_y_mascaras(self):
        x, y, mascara, nombres = expandir_horizontes(self.datos, 'B')
        self.assertEqual(len(x), 3 * 90)
        self.assertEqual(x.shape[1], len(nombres))
        np.testing.assert_array_equal(y, self.datos['y'].ravel())
        np.testing.assert_array_equal(mascara, np.isfinite(y))
        np.testing.assert_array_equal(x[:90, nombres.index('horizonte_dias')], np.arange(1, 91))
        for j, nombre in enumerate(self.datos['nombres_futuro']):
            np.testing.assert_array_equal(x[:90, nombres.index(f'{nombre}_objetivo')],
                                           self.datos['X_futuro'][0, :, j])

    def test_grupo_a_no_usa_regiones_ni_etiquetas(self):
        x, nombres = caracteristicas(self.datos, 'A')
        alterado = {k: v.copy() for k, v in self.datos.items()}
        columnas = [i for i, n in enumerate(alterado['nombres_hist'])
                    if any(r in n for r in ['junin', 'ayacucho', 'huanuco'])]
        alterado['X_hist'][:, :, columnas] = 9876
        alterado['y'][:] = 9876
        xa, nombres_a = caracteristicas(alterado, 'A')
        np.testing.assert_array_equal(x, xa)
        self.assertEqual(nombres, nombres_a)
        xb, nombres_b = caracteristicas(alterado, 'B')
        self.assertGreater(xb.shape[1], x.shape[1])
        self.assertTrue(any('junin' in n for n in nombres_b))

    def test_persistencia_usa_ultimo_observado(self):
        alterado = {k: v.copy() for k, v in self.datos.items()}
        idx = list(alterado['nombres_hist']).index('precio_lima')
        alterado['X_hist'][:, -1, idx] = np.nan
        pred = persistencia(alterado)
        np.testing.assert_array_equal(pred[:, 0], alterado['X_hist'][:, -2, idx])
        np.testing.assert_array_equal(pred[:, 0], pred[:, -1])

    def test_metricas_excluyen_objetivos_ausentes(self):
        y = np.ones((2, 90), dtype=np.float32)
        y[0, 0] = np.nan
        pred = np.full_like(y, 3.)
        tabla = metricas(y, pred, np.isfinite(y), 2., 'ejemplo', 'test')
        total = tabla.iloc[0]
        self.assertEqual(total.n, 179)
        self.assertEqual(total.MAE, 2.)
        self.assertEqual(total.RMSE, 2.)
        self.assertEqual(total.MASE, 1.)

    def test_entrenamiento_real_pequeno_y_corte_temporal(self):
        original = cargar_ventanas('validacion')
        val = {k: v[:2].copy() if k not in ['nombres_hist', 'nombres_futuro'] else v.copy()
               for k, v in original.items()}
        modelo, pred, info = entrenar_candidato(self.datos, val, 'A', 3, max_arboles=3)
        self.assertEqual(pred.shape, val['y'].shape)
        self.assertTrue(np.isfinite(pred).all())
        self.assertGreater(info['arboles_elegidos'], 0)
        self.assertEqual(modelo.get_params()['tree_method'], 'hist')
        with self.assertRaises(AssertionError):
            entrenar_candidato(val, self.datos, 'A', 3, max_arboles=3)


if __name__ == '__main__':
    unittest.main()
