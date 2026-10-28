"""Pruebas de la arquitectura oficial, máscaras y desplazamiento del pronóstico."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from comparar_historiales import cargar_train, seleccionar_filas
from modelar_nbeatsx import (
    preparar_tensores, crear_modelo, pasar_modelo, perdida_enmascarada,
    entrenar, predecir, cargar_checkpoint,
)


class NBEATSxTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        datos = cargar_train()
        cls.datos = seleccionar_filas(datos, np.arange(len(datos['y'])) < 4)

    def test_inputs_sin_etiquetas_futuras_y_grupo_a_sin_regiones(self):
        original = preparar_tensores(self.datos, 'A')
        cambiado = {k: v.copy() for k, v in self.datos.items()}
        cambiado['y'][:] = 9999.
        nombres = list(cambiado['nombres_hist'])
        columnas = [i for i, n in enumerate(nombres)
                    if any(r in n for r in ['ayacucho', 'junin', 'huanuco'])]
        cambiado['X_hist'][:, :, columnas] = 9999.
        otro = preparar_tensores(cambiado, 'A')
        for campo in ['insample_y', 'insample_mask', 'hist_exog', 'futr_exog', 'centro', 'escala']:
            torch.testing.assert_close(original[campo], otro[campo], rtol=0, atol=0)

    def test_puente_d_y_forma_oficial(self):
        for grupo in ['A', 'B']:
            datos = preparar_tensores(self.datos, grupo)
            self.assertEqual(tuple(datos['futr_exog'].shape[1:]), (15, 4))
            modelo = crear_modelo(grupo, 123)
            modelo.eval()
            pred = pasar_modelo(modelo, datos, slice(None))
            self.assertEqual(tuple(pred.shape), (4, 7))
            # El futuro real comienza después del calendario puente D.
            esperado = (self.datos['X_futuro'] - [0, 1, 1, 0]) / [6, 11, 365, 1]
            np.testing.assert_allclose(datos['futr_exog'][:, 8:].numpy(), esperado, atol=1e-7)

    def test_normalizacion_causal_mascaras_y_faltantes(self):
        cambiado = {k: v.copy() for k, v in self.datos.items()}
        idx = list(cambiado['nombres_hist']).index('precio_lima')
        cambiado['X_hist'][0, -1, idx] = np.nan
        datos = preparar_tensores(cambiado, 'B')
        self.assertEqual(datos['insample_mask'][0, -1, 0].item(), 0.)
        self.assertEqual(datos['insample_y'][0, -1, 0].item(), 0.)
        self.assertTrue(all(torch.isfinite(t).all() for t in datos.values()))
        cambiado['X_hist'][:, :-7, :] = 9999.
        otro = preparar_tensores(cambiado, 'B')
        for campo in ['insample_y', 'hist_exog', 'centro', 'escala']:
            torch.testing.assert_close(datos[campo], otro[campo], rtol=0, atol=0)

    def test_perdida_excluye_objetivos_ausentes(self):
        pred = torch.tensor([[1., 999.]])
        real = torch.tensor([[3., 0.]])
        mascara = torch.tensor([[1., 0.]])
        self.assertEqual(perdida_enmascarada(pred, real, mascara).item(), 2.)

    def test_ventana_sin_lima_no_inventa_historia(self):
        cambiado = {k: v.copy() for k, v in self.datos.items()}
        idx = list(cambiado['nombres_hist']).index('precio_lima')
        cambiado['X_hist'][0, -7:, idx] = np.nan
        datos = preparar_tensores(cambiado, 'A')
        self.assertEqual(datos['centro'][0].item(), 0.)
        self.assertEqual(datos['escala'][0].item(), 1.)
        self.assertEqual(datos['insample_mask'][0].sum().item(), 0.)
        np.testing.assert_array_equal(datos['y'][0].numpy(), self.datos['y'][0])

    def test_entrenamiento_checkpoint_y_reproducibilidad(self):
        datos = preparar_tensores(self.datos, 'A')
        modelo, curva, info = entrenar(datos, datos, 'A', 123, max_pasos=2)
        self.assertEqual(info['paso_elegido'], 2)
        self.assertEqual(len(curva), 1)
        pred = predecir(modelo, datos)
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / 'modelo.pt'
            torch.save(dict(state_dict=modelo.state_dict(), grupo='A', semilla=123), ruta)
            recargado = cargar_checkpoint(ruta)
            np.testing.assert_array_equal(pred, predecir(recargado, datos))
        otro, _, _ = entrenar(datos, None, 'A', 123, pasos_fijos=2)
        np.testing.assert_array_equal(pred, predecir(otro, datos))


if __name__ == '__main__':
    unittest.main()
