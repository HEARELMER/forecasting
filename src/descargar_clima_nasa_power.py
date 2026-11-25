"""Descarga diaria de NASA POWER para los 30 distritos preseleccionados.

Guarda la respuesta JSON cruda por distrito en data/raw/clima_nasa_power y un
manifiesto con huellas. No transforma ni imputa nada.
"""
import hashlib, io, json, sys, time
from pathlib import Path
import pandas as pd, requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/clima_nasa_power'
CENT = ROOT / 'data/raw/ubigeo_centroides/ubigeo_distrito_aumentado.csv'
NB = ROOT / 'data/select/zonas_productoras_2025.ipynb'
COORD = ROOT / 'configs/zonas_clima_coordenadas.csv'
URL = 'https://power.larc.nasa.gov/api/temporal/daily/point'
PARAMS = 'PRECTOTCORR,T2M,T2M_MAX,T2M_MIN'
INICIO, FIN = '20150101', '20261024'


def sha(b): return hashlib.sha256(b).hexdigest()


def zonas():
    nb = json.load(open(NB))
    src = ''.join(nb['cells'][1]['source'])
    csv = src.split("resumen_csv = '")[1].split("'\ndf")[0].encode().decode('unicode_escape')
    d = pd.read_csv(io.StringIO(csv), dtype={'COD_UBIGEO': str})
    d = d[d.seleccionado][['DEPARTAMENTO', 'PROVINCIA', 'DISTRITO', 'COD_UBIGEO', 'categoria', 'puesto_descriptivo']]
    u = pd.read_csv(CENT, dtype=str)[['inei', 'latitude', 'longitude', 'altitude']]
    m = d.merge(u, left_on='COD_UBIGEO', right_on='inei', how='left').drop(columns='inei')
    m[['latitude', 'longitude', 'altitude']] = m[['latitude', 'longitude', 'altitude']].astype(float)
    assert m.latitude.notna().all() and len(m) == 30
    return m


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    z = zonas(); COORD.parent.mkdir(exist_ok=True); z.to_csv(COORD, index=False)
    manifiesto = []
    for r in z.itertuples():
        f = RAW / f'{r.COD_UBIGEO}_{r.DISTRITO.split(" (")[0].replace(" ", "_")}.json'
        if not f.exists():
            q = dict(parameters=PARAMS, community='AG', longitude=round(r.longitude, 4),
                     latitude=round(r.latitude, 4), start=INICIO, end=FIN, format='JSON')
            for intento in range(4):
                resp = requests.get(URL, params=q, timeout=120)
                if resp.status_code == 200: break
                time.sleep(5 * (intento + 1))
            resp.raise_for_status()
            f.write_bytes(resp.content); time.sleep(1)
        b = f.read_bytes(); j = json.loads(b)
        manifiesto.append(dict(archivo=f.name, ubigeo=r.COD_UBIGEO, sha256=sha(b), bytes=len(b),
                               lat_consulta=r.latitude, lon_consulta=r.longitude,
                               lat_celda_api=j['geometry']['coordinates'][1], lon_celda_api=j['geometry']['coordinates'][0],
                               elevacion_api=j['geometry']['coordinates'][2],
                               api=j['header']['api'], fuentes=j['header']['sources'],
                               fill_value=j['header']['fill_value'], time_standard=j['header']['time_standard']))
        print(f.name, 'ok', flush=True)
    (RAW / 'manifiesto.json').write_text(json.dumps(dict(
        parametros=PARAMS, inicio=INICIO, fin=FIN, comunidad='AG', url=URL,
        centroides_sha256=sha(CENT.read_bytes()), archivos=manifiesto), indent=1, ensure_ascii=False))


if __name__ == '__main__':
    sys.exit(main())
