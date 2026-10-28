"""Casos temporales que no pueden verificarse solo mirando los CSV."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from preprocesamiento_knn import (
    PRECIOS, REGIONES, cargar_diario, construir_ventanas, imputar_knn,
    preparar_versiones, seleccionar_k,
)


def ejemplo(valores):
    df = pd.DataFrame(valores, columns=PRECIOS)
    df.insert(0, 'fecha', pd.date_range('2020-01-01', periods=len(df)))
    return df


class KNNTemporalTest(unittest.TestCase):
    def test_sin_futuro_sin_cascada_y_conservacion(self):
        df = ejemplo([[1., 10., 2., 3.], [1., np.nan, 2., 3.],
                      [1., np.nan, 2., 3.], [1., 1000., 2., 3.]])
        out, audit = imputar_knn(df, 10, '2020-01-04')
        self.assertEqual(out.loc[1, 'precio_ayacucho'], 10.)
        self.assertEqual(out.loc[2, 'precio_ayacucho'], 10.)
        self.assertEqual(out.loc[3, 'precio_ayacucho'], 1000.)
        self.assertTrue(audit.vecinos_usados.eq(1).all())
        self.assertTrue(audit.fechas_donantes.eq('2020-01-01').all())

    def test_inicio_sin_vecinos_y_sin_componentes(self):
        df = ejemplo([[np.nan, np.nan, np.nan, np.nan],
                      [1., 2., 3., 4.], [np.nan, np.nan, np.nan, np.nan]])
        out, audit = imputar_knn(df, 3, '2020-01-03')
        self.assertTrue(out.loc[[0, 2], PRECIOS].isna().all().all())
        self.assertTrue(audit.vecinos_usados.eq(0).all())

    def test_distancia_ajustada_y_promedio_uniforme(self):
        df = ejemplo([[1., 10., np.nan, np.nan], [1.5, 20., 1.5, 1.5],
                      [2., np.nan, 2., 2.]])
        uno, _ = imputar_knn(df, 1, '2020-01-02')
        dos, _ = imputar_knn(df, 2, '2020-01-02')
        self.assertEqual(uno.loc[2, 'precio_ayacucho'], 20.)
        self.assertEqual(dos.loc[2, 'precio_ayacucho'], 15.)

    def test_congelar_donantes(self):
        df = ejemplo([[1., 10., 1., 1.], [2., 20., 2., 2.],
                      [2., np.nan, 2., 2.]])
        out, _ = imputar_knn(df, 1, '2020-01-01')
        self.assertEqual(out.loc[2, 'precio_ayacucho'], 10.)

    def test_ventanas_mascaras_y_fronteras(self):
        n = 420
        df = ejemplo(np.ones((n, 4)))
        for col in ['dia_semana', 'mes', 'dia_del_anio', 'es_feriado']:
            df[col] = 0
        for precio in PRECIOS:
            df[f'observado_{precio}'] = 1
        for region in REGIONES:
            df[f'imputado_{region}'] = 0
            df[f'ausente_{region}'] = 0
        df.loc[250, 'precio_lima'] = np.nan
        df.loc[250, 'observado_precio_lima'] = 0
        df.loc[100, 'precio_junin'] = np.nan
        df.loc[100, 'observado_precio_junin'] = 0
        df.loc[100, 'ausente_junin'] = 1
        out = construir_ventanas(df, '2020-08-01', '2020-12-31')
        self.assertEqual(out['X_hist'].shape[1], 180)
        self.assertEqual(out['y'].shape[1], 90)
        self.assertTrue((out['fechas_objetivo'] >= np.datetime64('2020-08-01')).all())
        self.assertTrue((out['fechas_objetivo'] <= np.datetime64('2020-12-31')).all())
        np.testing.assert_array_equal(out['mascara_y'], np.isfinite(out['y']))
        self.assertTrue((~out['mascara_y']).any())
        self.assertTrue((~out['mascara_X_hist']).any())
        flat = np.concatenate([out['X_hist'].reshape(len(out['y']), -1),
                               out['X_futuro'].reshape(len(out['y']), -1)], axis=1)
        np.testing.assert_array_equal(flat, out['X_tabular'])
        self.assertEqual(flat.shape[1], len(out['nombres_tabular']))

    def test_test_no_cambia_train_ni_seleccion_k(self):
        diario, limites = cargar_diario()
        k, errores, mascara, _ = seleccionar_k(diario, limites)
        original, audit_original = preparar_versiones(diario, limites, k)
        modificado = diario.copy()
        modificado.loc[modificado.fecha >= limites['inicio_test'], PRECIOS] = 99999.
        k2, errores2, mascara2, _ = seleccionar_k(modificado, limites)
        self.assertEqual(k, k2)
        pd.testing.assert_frame_equal(errores, errores2)
        pd.testing.assert_frame_equal(mascara, mascara2)
        segundo, audit_segundo = preparar_versiones(modificado, limites, k2)
        pd.testing.assert_frame_equal(original['desarrollo'], segundo['desarrollo'])
        train = diario.fecha <= limites['fin_train']
        pd.testing.assert_frame_equal(original['final'].loc[train], segundo['final'].loc[train])
        for audit in [audit_original, audit_segundo]:
            usados = audit.loc[audit.vecinos_usados > 0]
            self.assertTrue((pd.to_datetime(usados.fecha_max_donante)
                             < pd.to_datetime(usados.fecha)).all())


if __name__ == '__main__':
    unittest.main()
