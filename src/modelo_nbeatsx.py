"""NBEATSx (NeuralForecast) con salida D..D+6 y entrada D-14..D-1."""
import copy
import logging
import time
import warnings

import numpy as np
import pandas as pd
import torch
from neuralforecast.models import NBEATSx

import datos_modelado as dm
import metricas as me

CFG = dm.CFG['nbeatsx']
CAL_MIN, CAL_RANGO = np.array([0, 1, 1, 0], np.float32), np.array([6, 11, 365, 1], np.float32)


def nombres_hist(grupo):
    n = ['observado_lima']
    if grupo != 'A':
        n += [f'{c}_{r}' for r in dm.REGIONES for c in ['precio', 'disponible', 'observado', 'imputado']]
    return n + dm.columnas_clima(grupo)


def tensores(v, grupo, stats):
    """Lima y regiones se normalizan con la media y desviación de Lima en la propia ventana."""
    lima = v['lima_hist']
    obs = np.isfinite(lima)
    n = np.maximum(obs.sum(1, keepdims=True), 1)
    centro = np.where(obs, lima, 0).sum(1, keepdims=True) / n
    escala = np.where(obs.any(1, keepdims=True), np.maximum(np.sqrt(np.where(obs, (lima - centro) ** 2, 0).sum(1, keepdims=True) / n), .05), 1.)
    canales = [obs.astype(np.float32)]
    if grupo != 'A':
        for j in range(3):
            p = v['reg_hist'][:, :, j]
            ok = np.isfinite(p)
            canales += [np.where(ok, (p - centro) / escala, 0), ok, v['obs_reg_hist'][:, :, j], v['imp_reg_hist'][:, :, j]]
    hist = np.concatenate([np.stack(canales, -1), dm.seleccion_clima(v, grupo, stats)], -1)
    cal = (np.concatenate([v['cal_hist'], v['cal_fut']], 1) - CAL_MIN) / CAL_RANGO
    t = dict(insample_y=np.where(obs, (lima - centro) / escala, 0)[:, :, None], insample_mask=obs[:, :, None],
             hist_exog=hist, futr_exog=cal, centro=centro, escala=escala,
             y=np.where(v['mascara_y'], v['y'], 0.), mascara_y=v['mascara_y'])
    t = {k: torch.as_tensor(x, dtype=torch.float32) for k, x in t.items()}
    assert all(torch.isfinite(x).all() for x in t.values())
    return t


def crear(grupo, semilla):
    torch.manual_seed(semilla)
    return NBEATSx(h=dm.H, input_size=dm.L, stack_types=['identity', 'exogenous'], n_blocks=[2, 1],
                   mlp_units=[[64, 64], [64, 64]], dropout_prob_theta=.1, activation='ReLU', scaler_type='identity',
                   hist_exog_list=nombres_hist(grupo), futr_exog_list=dm.CALENDARIO, random_seed=semilla)


def salida(modelo, t, idx):
    e = {k: t[k][idx] for k in ['insample_y', 'insample_mask', 'hist_exog', 'futr_exog']}
    e['stat_exog'] = None
    return modelo(e).squeeze(-1) * t['escala'][idx] + t['centro'][idx]


def perdida(pred, real, mascara):
    return ((pred - real).abs() * mascara).sum() / mascara.sum().clamp_min(1.)


def predecir(modelo, t):
    modelo.eval()
    with torch.no_grad():
        return np.concatenate([salida(modelo, t, slice(i, i + 512)).numpy() for i in range(0, len(t['y']), 512)])


def entrenar(tr, va, grupo, semilla, pasos_fijos=None):
    modelo = crear(grupo, semilla)
    opt = torch.optim.Adam(modelo.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    gen = torch.Generator().manual_seed(semilla)
    mejor, paso_mejor, espera, estado = np.inf, 0, 0, None
    limite = pasos_fijos or CFG['max_pasos']
    t0 = time.perf_counter()
    for paso in range(1, limite + 1):
        modelo.train()
        idx = torch.randint(len(tr['y']), (min(CFG['batch'], len(tr['y'])),), generator=gen)
        opt.zero_grad()
        loss = perdida(salida(modelo, tr, idx), tr['y'][idx], tr['mascara_y'][idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.)
        opt.step()
        if pasos_fijos is None and (paso % CFG['validar_cada'] == 0 or paso == limite):
            p = predecir(modelo, va)
            m = va['mascara_y'].numpy().astype(bool)
            mae = float(np.abs(p[m] - va['y'].numpy()[m]).mean())
            if mae < mejor - CFG['min_mejora']:
                mejor, paso_mejor, espera, estado = mae, paso, 0, copy.deepcopy(modelo.state_dict())
            else:
                espera += 1
                if espera >= CFG['paciencia']:
                    break
    if pasos_fijos is None:
        modelo.load_state_dict(estado)
    return modelo, dict(paso_elegido=paso_mejor if pasos_fijos is None else pasos_fijos, segundos=time.perf_counter() - t0)


def correr(grupos=None, guardar_modelos=False):
    logging.getLogger('lightning.fabric.utilities.seed').setLevel(logging.ERROR)
    logging.getLogger('pytorch_lightning.utilities.seed').setLevel(logging.ERROR)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    warnings.filterwarnings('ignore')
    carpeta = dm.ROOT / 'models/nbeatsx'
    if guardar_modelos:
        carpeta.mkdir(parents=True, exist_ok=True)
    salidas, ajustes = [], []
    for grupo in grupos or dm.CFG['grupos']:
        for p in dm.periodos():
            partes = {s: [] for s in dm.CFG['semillas']}
            for b in dm.bloques(p):
                tr, ev, st = dm.conjunto(b)
                if not len(ev['y']):
                    continue
                internas = [(tensores(a, grupo, st), tensores(v, grupo, st)) for a, v in dm.internas(tr)]
                ttr, tev = tensores(tr, grupo, st), tensores(ev, grupo, st)
                if grupo == dm.CFG['grupos'][0]:
                    salidas.append(me.tabla(ev, me.persistencia(ev), 'Persistencia', 'ref', p['nombre']))
                for s in dm.CFG['semillas']:
                    # los pasos se eligen con la validación interna; el modelo final usa todo el entrenamiento
                    pasos = int(np.median([entrenar(ta, tv, grupo, s)[1]['paso_elegido'] for ta, tv in internas]))
                    modelo, info = entrenar(ttr, None, grupo, s, pasos)
                    partes[s].append(me.tabla(ev, predecir(modelo, tev), 'NBEATSx', grupo, p['nombre'], s))
                    ajustes.append(dict(grupo=grupo, periodo=p['nombre'], corte=b['corte'], semilla=s, **info))
                    if guardar_modelos:
                        torch.save(modelo.state_dict(), carpeta / f"{p['nombre']}_{b['corte']}_{grupo}_s{s}.pt")
            salidas += [x for v in partes.values() for x in v]
            print('NBEATSx', grupo, p['nombre'], flush=True)
    return pd.concat(salidas, ignore_index=True), pd.DataFrame(ajustes)
