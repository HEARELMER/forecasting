"""Raw NASA POWER -> tablas diarias interim y resumen regional causal (sin imputar)."""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/clima_nasa_power'
INT = ROOT / 'data/interim/clima'
OUT = ROOT / 'data/processed/clima'
VARS = ['PRECTOTCORR', 'T2M', 'T2M_MAX', 'T2M_MIN']


def main():
    INT.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    z = pd.read_csv(ROOT / 'configs/zonas_clima_coordenadas.csv', dtype={'COD_UBIGEO': str})
    man = {a['ubigeo']: a for a in json.load(open(RAW / 'manifiesto.json'))['archivos']}
    filas = []
    for r in z.itertuples():
        j = json.load(open(RAW / man[r.COD_UBIGEO]['archivo']))
        p = j['properties']['parameter']
        d = pd.DataFrame({v: pd.Series(p[v]) for v in VARS})
        d.index = pd.to_datetime(d.index, format='%Y%m%d'); d.index.name = 'fecha'
        d = d.replace(j['header']['fill_value'], np.nan).reset_index()
        d.insert(0, 'COD_UBIGEO', r.COD_UBIGEO); d.insert(1, 'DEPARTAMENTO', r.DEPARTAMENTO)
        filas.append(d)
    t = pd.concat(filas, ignore_index=True)
    # celda MERRA-2 (0.5 x 0.625 grados) a la que cae cada punto
    z['celda_lat'] = (np.floor(z.latitude / 0.5) * 0.5 + 0.25).round(3)
    z['celda_lon'] = (np.floor((z.longitude + 180) / 0.625) * 0.625 - 180 + 0.3125).round(4)
    z['celda_id'] = z.celda_lat.astype(str) + '_' + z.celda_lon.astype(str)
    t = t.merge(z[['COD_UBIGEO', 'celda_id']], on='COD_UBIGEO')
    t.to_csv(INT / 'clima_distrital_diario.csv', index=False)
    z.to_csv(INT / 'zonas_celdas.csv', index=False)

    # series idénticas entre distritos = misma celda efectiva
    ident = (t.pivot(index='fecha', columns='COD_UBIGEO', values='PRECTOTCORR').round(6)
             .T.apply(lambda r: hashlib.md5(r.to_numpy().tobytes()).hexdigest(), axis=1))
    z['grupo_serie_identica'] = z.COD_UBIGEO.map(ident)
    z.to_csv(INT / 'zonas_celdas.csv', index=False)

    # resumen regional: media dentro de celda y luego media simple entre celdas
    u = t.groupby(['fecha', 'DEPARTAMENTO', 'celda_id'])[VARS].mean().reset_index()
    reg = u.groupby(['fecha', 'DEPARTAMENTO'])[VARS].mean().unstack('DEPARTAMENTO')
    reg.columns = [f'{v}_{d.lower()}' for v, d in reg.columns]
    reg = reg.rename(columns=lambda c: c.replace('PRECTOTCORR', 'precip').replace('T2M_MAX', 'tmax')
                     .replace('T2M_MIN', 'tmin').replace('T2M', 'tmed'))
    reg.reset_index().to_csv(OUT / 'clima_regional_diario.csv', index=False)
    info = dict(distritos=len(z), celdas_merra2_unicas=int(z.celda_id.nunique()),
                grupos_series_identicas=int(z.grupo_serie_identica.nunique()),
                celdas_por_region=z.groupby('DEPARTAMENTO').celda_id.nunique().to_dict(),
                faltantes=int(t[VARS].isna().sum().sum()), filas=len(t),
                rango=[str(t.fecha.min().date()), str(t.fecha.max().date())])
    (OUT / 'resumen_clima.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1)); print(reg.describe().T[['count', 'mean', 'min', 'max']])


if __name__ == '__main__':
    main()
