"""Auditoría y preparación diaria; sin imputación, rezagos ni modelado."""
from pathlib import Path
from html.parser import HTMLParser
import argparse
import hashlib
import importlib.metadata
import json
import platform
import re

import holidays
from holidays.constants import PUBLIC
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FUENTES = {'lima': 'mlima', 'ayacucho': 'ayacucho', 'junin': 'junin', 'huanuco': 'huanuco'}
CONFIRMACION_USUARIO = (
    'En esta sesión el usuario confirmó que Lima corresponde al mismo concepto que las '
    'otras fuentes: precio mayorista, soles por kilogramo. El HTML de Lima solo acredita '
    'Lima Metropolitana y una leyenda genérica S/. x Kg., S/. x Lt. o S/. x Unid. '
    'El nombre de un establecimiento específico y la metodología del promedio no constan.'
)


class TablaHTML(HTMLParser):
    """Lee los reportes locales .xls que realmente son HTML, sin dependencias extra."""
    def __init__(self):
        super().__init__()
        self.filas, self.textos, self.fila, self.celda = [], [], [], None

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.fila = []
        if tag in ('td', 'th'):
            self.celda = []

    def handle_data(self, data):
        self.textos.append(data)
        if self.celda is not None:
            self.celda.append(data)

    def handle_endtag(self, tag):
        if tag in ('td', 'th') and self.celda is not None:
            self.fila.append(' '.join(''.join(self.celda).split()))
            self.celda = None
        if tag == 'tr' and self.fila:
            self.filas.append(self.fila)


def leer_reporte(path, region):
    parser = TablaHTML()
    parser.feed(path.read_text(encoding='latin1'))
    texto = ' '.join(parser.textos)
    assert re.search(r'papa\s+canch[aá]n', texto, re.I), path
    filas = [r for r in parser.filas if re.fullmatch(r'\d{2}/\d{2}/\d{4}', r[0])]
    columnas = ['fecha', 'precio_reporte'] if region == 'lima' else [
        'fecha', 'unidad_original', 'equivalencia_kg', 'precio_reporte',
        'unidad_minorista', 'equivalencia_minorista', 'precio_minorista_reporte']
    df = pd.DataFrame(filas, columns=columnas)
    df['fecha'] = pd.to_datetime(df.fecha, format='%d/%m/%Y', errors='raise')
    assert not df.fecha.duplicated().any(), f'Reporte con fechas repetidas: {path}'
    return df, texto[:450]


def cargar_fuentes(root=ROOT):
    """CSV como universo; HTML solo verifica valores y recupera metadatos por fecha."""
    fuentes, metadatos = {}, {}
    for region, prefijo in FUENTES.items():
        path = root / f'data/raw/{prefijo}_precio_canchan.csv'
        reporte_path = path.with_suffix('.xls')
        contenido = path.read_bytes()
        contenido.decode('ascii')  # Todos los CSV actuales son ASCII, subconjunto de UTF-8.
        original = pd.read_csv(path, sep=',', encoding='utf-8', dtype=str, keep_default_na=False)
        originales = original.columns.tolist()
        duplicados_exactos = int(original.duplicated().sum())
        original = original.assign(fila_csv=np.arange(2, len(original) + 2))
        df = original.drop_duplicates(subset=originales).copy()
        df.columns = df.columns.str.strip()
        for col in df.columns.drop('fila_csv'):
            df[col] = df[col].str.strip()
        df['fecha_original'] = df.fecha
        assert df.fecha.str.fullmatch(r'\d{2}/\d{2}/\d{4}').all()
        df['fecha'] = pd.to_datetime(df.fecha, format='%d/%m/%Y', errors='raise')
        assert (df.fecha.dt.day > 12).any(), 'Falta evidencia interna del orden día/mes'
        if df.fecha.duplicated().any():
            raise ValueError(f'{region}: fechas repetidas no idénticas; revisar cotizaciones sin agregarlas')
        reporte, evidencia = leer_reporte(reporte_path, region)
        df = df.merge(reporte, on='fecha', how='left', validate='one_to_one', indicator=True)
        assert df['_merge'].eq('both').all(), f'{region}: fecha CSV sin respaldo HTML'
        df = df.drop(columns='_merge')
        columna = 'precio_prom' if region == 'lima' else 'precio_prom_mayorista'
        precio = pd.to_numeric(df[columna].replace('', np.nan), errors='coerce')
        respaldo = pd.to_numeric(df.precio_reporte.replace('', np.nan), errors='raise')
        coincide = pd.Series(np.isclose(precio, respaldo, equal_nan=True), index=df.index)
        df['discrepancia_csv_reporte'] = (~coincide).astype('int8')
        if region != 'lima':
            minorista = pd.to_numeric(df.precio_prom_minorista.replace('', np.nan), errors='coerce')
            respaldo_minorista = pd.to_numeric(df.precio_minorista_reporte.replace('', np.nan), errors='raise')
            assert np.allclose(minorista, respaldo_minorista, equal_nan=True)
            eq = pd.to_numeric(df.equivalencia_kg.replace('', np.nan), errors='raise')
            assert df.loc[precio.notna() & coincide, 'unidad_original'].isin(['Kilogramo', 'Saco normal']).all()
            assert eq[precio.notna() & coincide].gt(0).all()
            assert eq[df.unidad_original.eq('Kilogramo')].eq(1).all()
            assert eq[df.unidad_original.eq('Saco normal')].eq(100).all()
        else:
            df['unidad_original'] = 'kg (confirmación del usuario)'
            df['equivalencia_kg'] = '1'
            eq = pd.Series(1.0, index=df.index)
        df['precio_original_numerico'] = precio
        df['precio_sospechoso'] = (precio.notna() & (precio <= 0)).astype('int8')
        df['precio_normalizado_kg'] = (precio / eq).where(precio.gt(0) & coincide)
        df['motivo_no_utilizable'] = np.select(
            [~coincide, df[columna].eq(''), precio.isna(), precio.le(0)],
            ['discrepancia_csv_reporte', 'faltante_original', 'no_numerico', 'cero_o_negativo'],
            default='')
        df['fuente_csv'] = str(path.relative_to(root))
        df['fuente_reporte'] = str(reporte_path.relative_to(root))
        df['variedad_reporte'] = 'Papa Canchan'
        df['tipo_precio'] = 'promedio mayorista' if region != 'lima' else 'promedio; mayorista confirmado por usuario'
        df['moneda'] = 'PEN (confirmación del usuario)'
        fuentes[region] = df.sort_values('fecha').reset_index(drop=True)
        metadatos[region] = {
            'csv': str(path.relative_to(root)), 'reporte': str(reporte_path.relative_to(root)),
            'sha256_csv': hashlib.sha256(contenido).hexdigest(),
            'sha256_reporte': hashlib.sha256(reporte_path.read_bytes()).hexdigest(),
            'codificacion_csv': 'ASCII compatible con UTF-8', 'separador': ',',
            'codificacion_reporte': 'latin1; HTML con extensión .xls',
            'encabezados_originales': originales, 'columna_precio': columna,
            'tipos_lectura': 'str para conservar textos; fecha datetime64; precio numérico tras auditoría',
            'filas_originales': len(original), 'duplicados_exactos_eliminados': duplicados_exactos,
            'evidencia_reporte': evidencia, 'confirmacion_usuario': CONFIRMACION_USUARIO,
            'mercado': 'Lima Metropolitana; establecimiento no identificado' if region == 'lima' else f'Mercados mayoristas y minoristas de {region}; establecimiento no identificado',
            'fechas_ambiguas_sin_contexto': int(((df.fecha.dt.day <= 12) & (df.fecha.dt.month <= 12)).sum()),
            'formato_fecha': '%d/%m/%Y explícito; días >12 y reportes respaldan día/mes',
            'conversion_saco_100kg': int(df.unidad_original.eq('Saco normal').sum()),
            'discrepancias_csv_reporte': int((~coincide).sum()),
        }
    return fuentes, metadatos


def auditar(fuentes, metadatos):
    resumen, precios, extremos, semanas = [], [], [], []
    for region, df in fuentes.items():
        calendario = pd.date_range(df.fecha.min(), df.fecha.max(), freq='D')
        resumen.append(dict(fuente=region, inicio=df.fecha.min(), fin=df.fecha.max(),
            filas=metadatos[region]['filas_originales'], fechas_unicas=df.fecha.nunique(),
            duplicados_exactos=metadatos[region]['duplicados_exactos_eliminados'],
            fechas_repetidas_no_identicas=int(df.fecha.duplicated().sum()),
            fechas_faltantes_originales=0, dias_calendario=len(calendario),
            dias_sin_registro=len(calendario.difference(df.fecha)),
            precios_validos=int(df.precio_normalizado_kg.notna().sum()),
            discrepancias_csv_reporte=int(df.discrepancia_csv_reporte.sum()),
            dias_sin_precio_valido=len(calendario)-int(df.precio_normalizado_kg.notna().sum())))
        columnas = ['precio_prom'] if region == 'lima' else ['precio_prom_mayorista', 'precio_prom_minorista']
        for col in columnas:
            serie = pd.to_numeric(df[col].replace('', np.nan), errors='coerce')
            precios.append(dict(fuente=region, columna=col, faltantes_originales=int(df[col].eq('').sum()),
                no_numericos=int((df[col].ne('') & serie.isna()).sum()), ceros=int(serie.eq(0).sum()),
                negativos=int(serie.lt(0).sum()), minimo_original=serie.min(), maximo_original=serie.max()))
        # Diagnóstico descriptivo sobre precios en kg; nunca decide exclusiones.
        p = df.precio_normalizado_kg
        q1, q3 = p.quantile([.25, .75]); iqr = q3-q1
        marcado = p.lt(q1-1.5*iqr) | p.gt(q3+1.5*iqr)
        metadatos[region]['extremos_iqr_descriptivos_conservados'] = int(marcado.sum())
        metadatos[region]['limites_iqr_descriptivos'] = [float(q1-1.5*iqr), float(q3+1.5*iqr)]
        ex = df.loc[marcado, ['fecha', 'precio_original_numerico', 'unidad_original', 'precio_normalizado_kg']].copy()
        ex.insert(0, 'fuente', region); extremos.append(ex)
        for dia in range(7):
            total = int((calendario.dayofweek == dia).sum())
            registros = int(df.fecha.dt.dayofweek.eq(dia).sum())
            semanas.append(dict(fuente=region, dia_semana=dia, dias_calendario=total,
                dias_con_registro=registros, proporcion_con_registro=registros/total))
    return pd.DataFrame(resumen), pd.DataFrame(precios), pd.concat(extremos), pd.DataFrame(semanas)


def integrar(fuentes):
    series = {r: d[['fecha', 'precio_normalizado_kg']].rename(columns={'precio_normalizado_kg': f'precio_{r}'}) for r, d in fuentes.items()}
    alineados = series['lima'].dropna(subset=['precio_lima']).copy()
    for region in ('ayacucho', 'junin', 'huanuco'):
        alineados = alineados.merge(series[region], on='fecha', how='left', validate='one_to_one')
        alineados[f'ausente_{region}'] = alineados[f'precio_{region}'].isna().astype('int8')
    # El universo completo de fechas de los CSV permite distinguir ausencia de registro y de precio.
    calendario = pd.DataFrame({'fecha': pd.date_range(min(d.fecha.min() for d in fuentes.values()), max(d.fecha.max() for d in fuentes.values()), freq='D')})
    for region, df in fuentes.items():
        calendario = calendario.merge(series[region], on='fecha', how='left', validate='one_to_one')
        calendario[f'hay_registro_{region}'] = calendario.fecha.isin(df.fecha).astype('int8')
        calendario[f'hay_precio_valido_{region}'] = calendario[f'precio_{region}'].notna().astype('int8')
    orden = ['fecha'] + [f'precio_{r}' for r in FUENTES]
    orden += [f'ausente_{r}' for r in ('ayacucho', 'junin', 'huanuco')]
    return alineados[orden].sort_values('fecha').reset_index(drop=True), calendario


def agregar_calendario(df):
    result = df.copy()
    years = sorted(result.fecha.dt.year.unique().tolist())
    peru = holidays.country_holidays('PE', years=years, language='es', categories=PUBLIC, observed=False)
    assert all(any(d.year == y for d in peru) for y in years)
    # Comprobaciones históricas de las reglas que realmente contiene holidays 0.107.
    historia = holidays.country_holidays('PE', years=range(2015, 2027), language='es', categories=PUBLIC, observed=False)
    for fecha, esperado in [('2021-08-06', False), ('2022-08-06', True), ('2021-12-09', False), ('2022-12-09', True), ('2022-07-23', False), ('2023-07-23', True), ('2023-06-07', False), ('2024-06-07', True)]:
        assert (pd.Timestamp(fecha).date() in historia) == esperado
    result['dia_semana'] = result.fecha.dt.dayofweek  # lunes=0, domingo=6
    result['mes'] = result.fecha.dt.month
    result['dia_del_anio'] = result.fecha.dt.dayofyear
    result['nombre_feriado'] = result.fecha.map(lambda d: peru.get(d.date(), ''))
    result['es_feriado'] = result.nombre_feriado.ne('').astype('int8')
    detalle = pd.DataFrame(sorted(peru.items()), columns=['fecha', 'nombre_feriado'])
    return result, detalle


def separar_temporal(df):
    assert df.fecha.is_unique and df.fecha.is_monotonic_increasing
    assert df.precio_lima.notna().all()
    n_train = len(df) * 80 // 100
    assert 0 < n_train < len(df)
    train, test = df.iloc[:n_train].copy(), df.iloc[n_train:].copy()
    verificar_split(df, train, test)
    resumen = pd.DataFrame([
        dict(conjunto=nombre, filas=len(parte), inicio=parte.fecha.min(),
             fin=parte.fecha.max(), proporcion=len(parte)/len(df))
        for nombre, parte in [('train', train), ('test', test)]
    ])
    return train, test, resumen


def verificar_split(df, train, test):
    assert df.fecha.is_unique and df.fecha.is_monotonic_increasing
    assert train.fecha.is_unique and train.fecha.is_monotonic_increasing
    assert test.fecha.is_unique and test.fecha.is_monotonic_increasing
    assert train.fecha.max() < test.fecha.min()
    assert set(train.fecha).isdisjoint(test.fecha)
    assert len(train)+len(test) == len(df)
    assert train.columns.equals(df.columns) and test.columns.equals(df.columns)
    assert train.precio_lima.notna().all() and test.precio_lima.notna().all()
    for region in ('ayacucho', 'junin', 'huanuco'):
        assert df[f'ausente_{region}'].eq(df[f'precio_{region}'].isna().astype(int)).all()
    pd.testing.assert_frame_equal(pd.concat([train, test], ignore_index=True), df.reset_index(drop=True))


def describir_cobertura(alineados):
    filas = []
    for region in FUENTES:
        p = alineados[f'precio_{region}']
        filas.append(dict(fuente=region, observaciones_lima=len(alineados), disponibles=int(p.notna().sum()), faltantes=int(p.isna().sum()), cobertura_pct=100*p.notna().mean()))
    return pd.DataFrame(filas)


def graficar_lima(train, test):
    fig, ax = plt.subplots(figsize=(12, 4))
    for nombre, parte, color in [('Entrenamiento', train, '#126782'), ('Prueba (descriptiva)', test, '#d97706')]:
        serie = parte.set_index('fecha').precio_lima.asfreq('D')
        ax.plot(serie.index, serie, label=nombre, color=color, linewidth=.8)
    ax.axvline(test.fecha.min(), color='black', ls='--', lw=1, label=f'Inicio test: {test.fecha.min():%Y-%m-%d}')
    ax.set(title='Papa Canchán · Lima · separación cronológica 80/20', xlabel='Fecha', ylabel='Precio promedio (S/ por kg)*')
    ax.legend(loc='upper left'); fig.autofmt_xdate(); fig.tight_layout(rect=(0, .05, 1, 1))
    fig.text(.02, .015, '* Unidad de Lima y moneda confirmadas por el usuario; establecimiento pendiente.', fontsize=8)
    return fig


def graficar_cobertura(alineados, cobertura):
    fig2, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for region in ('ayacucho', 'junin', 'huanuco'):
        serie = alineados.set_index('fecha')[f'precio_{region}'].asfreq('D')
        axes[0].plot(serie.index, serie, marker='.', markersize=1, lw=.4, label=region.title())
    axes[0].set(title='Promedios mayoristas regionales por kg · sin imputar', ylabel='S/ por kg*'); axes[0].legend()
    matriz = cobertura[[f'hay_precio_valido_{r}' for r in FUENTES]].to_numpy().T
    axes[1].imshow(matriz, aspect='auto', interpolation='nearest', cmap='Blues', vmin=0, vmax=1,
        extent=[matplotlib.dates.date2num(cobertura.fecha.min()), matplotlib.dates.date2num(cobertura.fecha.max()), 3.5, -.5])
    axes[1].set_yticks(range(4), list(FUENTES)); axes[1].xaxis_date()
    axes[1].set(title='Cobertura diaria completa: azul = precio válido, blanco = ausencia', xlabel='Fecha')
    fig2.autofmt_xdate(); fig2.tight_layout(rect=(0, .04, 1, 1))
    fig2.text(.02, .015, '* Equivalencias de masa verificadas en los reportes; moneda confirmada por el usuario.', fontsize=8)
    return fig2


def graficar(alineados, cobertura, train, test):
    return graficar_lima(train, test), graficar_cobertura(alineados, cobertura)


def exportar(root, fuentes, metadatos, auditoria, auditoria_precios, extremos, semanas,
             alineados, calendario, feriados, train, test, resumen, cobertura):
    interim, processed, reportes = root/'data/interim', root/'data/processed', root/'reports'
    for directory in [interim, processed, reportes/'figures']:
        directory.mkdir(parents=True, exist_ok=True)
    def guardar(df, path):
        df.to_csv(path, index=False, date_format='%Y-%m-%d', encoding='utf-8', float_format='%.10g')
    for region, df in fuentes.items():
        guardar(df, interim/f'{region}_detalle_trazable.csv')
    for df, nombre in [(alineados, 'precios_canchan_diarios_alineados'), (calendario, 'cobertura_calendario_diario'),
                       (feriados, 'feriados_peru'), (auditoria, 'auditoria_fuentes'),
                       (auditoria_precios, 'auditoria_columnas_precio'), (extremos, 'extremos_descriptivos'),
                       (semanas, 'cobertura_dia_semana'), (cobertura, 'cobertura_sobre_lima')]:
        guardar(df, interim/f'{nombre}.csv')
    guardar(train, processed/'train.csv'); guardar(test, processed/'test.csv')
    guardar(resumen, processed/'resumen_split.csv')
    versiones = {p: importlib.metadata.version(p) for p in ['pandas', 'numpy', 'matplotlib', 'holidays', 'nbformat', 'nbclient', 'ipykernel']}
    metadata = {'fuentes': metadatos, 'versiones': versiones, 'python': platform.python_version(),
                'semantica': CONFIRMACION_USUARIO, 'sin_imputacion_ni_escalado': True,
                'unidad_salida': 'S/ por kg; moneda y mercado mayorista de Lima confirmados por usuario',
                'calendario': {'pais': 'PE', 'idioma': 'es', 'categoria': PUBLIC, 'observed': False}}
    (interim/'metadatos_preparacion.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    fig, fig2 = graficar(alineados, calendario, train, test)
    fig.savefig(reportes/'figures/lima_train_test.png', dpi=160)
    fig2.savefig(reportes/'figures/regiones_cobertura.png', dpi=160)
    plt.close(fig); plt.close(fig2)
    # Leer lo exportado confirma serialización, frontera y preservación de ausencias.
    recargados = [pd.read_csv(p, parse_dates=['fecha'], keep_default_na=False, na_values=['']) for p in [interim/'precios_canchan_diarios_alineados.csv', processed/'train.csv', processed/'test.csv']]
    verificar_split(*recargados)
    for region, meta in metadatos.items():
        assert hashlib.sha256((root/meta['csv']).read_bytes()).hexdigest() == meta['sha256_csv']
        assert hashlib.sha256((root/meta['reporte']).read_bytes()).hexdigest() == meta['sha256_reporte']
    escribir_informe(reportes, auditoria, auditoria_precios, cobertura, resumen, alineados, metadatos, versiones, fuentes, feriados)


def tabla_md(df):
    copia = df.copy()
    for col in copia.select_dtypes(include=['datetime']).columns:
        copia[col] = copia[col].dt.strftime('%Y-%m-%d')
    def formato(v):
        return f'{v:.4f}' if isinstance(v, float) else str(v)
    return '\n'.join(['| '+' | '.join(copia.columns)+' |', '| '+' | '.join(['---']*len(copia.columns))+' |'] + ['| '+' | '.join(formato(v) for v in fila)+' |' for fila in copia.itertuples(index=False, name=None)])


def escribir_informe(reportes, auditoria, auditoria_precios, cobertura, resumen, alineados, metadatos, versiones, fuentes, feriados):
    completos = int(alineados[[f'precio_{r}' for r in FUENTES]].notna().all(axis=1).sum())
    inicio_comun = max(d.fecha.min() for d in fuentes.values())
    fin_comun = min(d.fecha.max() for d in fuentes.values())
    en_periodo = int(alineados.fecha.between(inicio_comun, fin_comun).sum())
    conversiones = metadatos['junin']['conversion_saco_100kg']
    unidades = pd.concat([d[['unidad_original', 'equivalencia_kg']].assign(fuente=r) for r,d in fuentes.items()]).groupby(['fuente','unidad_original','equivalencia_kg'], dropna=False).size().reset_index(name='filas')
    feriados_anuales = feriados.assign(anio=pd.to_datetime(feriados.fecha).dt.year).groupby('anio').size().reset_index(name='feriados_libreria')
    texto = f'''# Preparación diaria de precios de papa Canchán

## Alcance y procedencia

Auditoría, integración, descripción y hold-out cronológico. Sin modelos, validación interna,
ventanas supervisadas, rezagos, horizonte, imputación, escalado ni selección de variables.
El notebook `notebooks/01_preparacion_canchan.ipynb` es el entregable principal.

Se usaron los cuatro CSV locales: Lima realmente se llama `mlima_precio_canchan.csv`.
Sus cuatro compañeros `.xls` son HTML (latin1), no hojas Excel binarias. Permiten confirmar
Papa Canchan y cotejar **todos los precios CSV por fecha**, incluidos minoristas y faltantes;
las discrepancias se conservan y se señalan, sin inventar un valor corregido.
Los CSV son ASCII compatibles con UTF-8, separados por coma; Ayacucho tiene espacios en
encabezados y valores. Se conservan texto de fecha, precios originales, fila CSV (cabecera=1),
unidades, equivalencias y rutas en detalles intermedios. Los SHA-256 y encabezados exactos
están en `data/interim/metadatos_preparacion.json`. No se alteraron raw ni cambios ajenos.
Los reportes regionales incluyen datos anteriores a 2015: se usan solo como respaldo de los
CSV entregados, sin ampliar silenciosamente el universo. No consta URL de descarga ni
entidad emisora en estos archivos: no se atribuye una fuente institucional por conjetura.

## Significado y unidades

{CONFIRMACION_USUARIO}

Las regiones distinguen promedio mayorista de promedio minorista; se elige **mayorista**.
No se calcula (mínimo + máximo)/2. Los reportes no desagregan establecimientos ni calidades;
se conserva su promedio publicado sin una agregación adicional. La metodología de ese
promedio y los establecimientos concretos siguen pendientes de documentación.
Soles/PEN se registran como confirmación del usuario; los HTML regionales verifican masa.

{tabla_md(unidades)}

Junín tiene **{conversiones} cotizaciones en sacos de 100 kg** dentro del CSV: se divide
el precio publicado por la equivalencia de esa fecha (100 o 1), cotejada con el reporte.
No se infiere la unidad por magnitud ni se aplica una regla por año. Esta conversión física
no es escalado estadístico. No se interpreta el cambio saco/kg como un pico económico.
Las etiquetas S/ por kg de los gráficos usan esta evidencia y la confirmación del usuario.
El nombre canónico `precio_lima` se interpreta con este contrato de metadatos adjunto.

## Auditoría previa a transformar

Fechas interpretadas con `%d/%m/%Y`, nunca inferencia mes/día: existen días >12 y el
reporte respalda el orden. Los conteos de fechas ambiguas si se aislaran del contexto se
conservan en metadatos; no quedan fechas inválidas. Los valores vacíos siguen ausentes.

{tabla_md(auditoria)}

Auditoría de **cada columna de precios original**, antes de conversión de unidades:

{tabla_md(auditoria_precios)}

Duplicados exactamente iguales se eliminan por todas las columnas de origen, antes de
normalizar. No se encontraron en estos archivos. Una fecha repetida no idéntica detiene el
script para revisión, sin escoger la primera ni promediar. No hay cotizaciones múltiples
por fecha en los CSV ni en los reportes de respaldo.
Ceros/negativos se marcarían sospechosos y quedarían sin precio utilizable, con el original
conservado; en Lima no se crearían objetivos. No se encontraron ceros ni negativos.

Extremos: `extremos_descriptivos.csv` identifica valores fuera de 1.5 IQR por fuente,
**después de convertir a kg**. Sus límites usan todo el periodo únicamente como resumen
visual; no se usan para limpiar, imputar, seleccionar variables o tomar decisiones de modelado.
No se elimina ningún extremo ni se afirma que sea error o pico real sin verificación externa.
Conteos conservados: {json.dumps({r:m['extremos_iqr_descriptivos_conservados'] for r,m in metadatos.items()}, ensure_ascii=False)}.

**Discrepancia de Ayacucho:** 2015-06-19 (0.61), 2024-02-19 (1.20),
2024-03-01 (1.25) y 2024-03-08 (1.25) tienen precio mayorista en CSV, pero precio,
unidad y equivalencia vacíos en HTML. No hay evidencia de cómo se obtuvieron esos valores.
Se preservan los originales en `ayacucho_detalle_trazable.csv`, con bandera
`discrepancia_csv_reporte=1`, y se dejan ausentes en `precio_ayacucho` sin atribuirles kg.
Esta cuarentena se basa en contradicciones documentales, no en resultados del test.
El único faltante mayorista original de Ayacucho sigue siendo un faltante distinto.

**Dato a revisar en Junín:** el 2024-04-03 ambos archivos publican precio 1.00 y el HTML
indica Saco normal, equivalencia 100 kg. La conversión trazable da 0.01 por kg, un extremo
inferior. Se conserva con esa unidad documentada y se señala para verificación en la fuente;
no se cambia a 1.00 por kg ni se decide que la unidad o el precio sean erróneos por conjetura.

## Cobertura e integración

Se hace **left join** sobre las fechas con precio Lima numérico y positivo; se conservan
los faltantes regionales y `ausente_ayacucho`, `ausente_junin`, `ausente_huanuco` (1=ausente).
`precios_canchan_diarios_alineados.csv` es una tabla de observaciones, no una cuadrícula
sin huecos. `cobertura_calendario_diario.csv` contiene todos los días entre el mínimo y
máximo de los CSV, con indicadores distintos de registro y de precio válido. Ningún hueco
recibe precios ficticios. Los gráficos interrumpen las líneas ante días ausentes.

{tabla_md(cobertura)}

El intervalo común de los cuatro CSV es {inicio_comun:%Y-%m-%d} a {fin_comun:%Y-%m-%d}:
recortarlo dejaría {en_periodo} observaciones Lima y perdería {len(alineados)-en_periodo}.
Exigir casos completos (inner join más eliminación de faltantes) dejaría solo {completos}
y perdería **{len(alineados)-completos}**. Ninguna de estas restricciones se aplica.
La cobertura por día de semana está en `cobertura_dia_semana.csv` (lunes=0).
Las regiones muestran publicaciones intermitentes, predominantemente lunes/miércoles/viernes;
Lima incluye sábados y domingos. El calendario oficial de publicación no fue aportado:
“día sin registro” describe ausencia, **no prueba un error**, incluso en fines de semana.
No se cambia a frecuencia semanal o mensual.

## Calendario determinista y feriados

Se agregan `dia_semana` (lunes=0), `mes` (1–12), `dia_del_anio` (1–366), `es_feriado`
(0/1) y `nombre_feriado` (vacío si no aplica). holidays **{versiones['holidays']}**, país PE,
idioma es, categoría PUBLIC, `observed=False`, para todos los años presentes.
La librería ya estaba instalada; no fue necesario instalar paquetes.
[Documentación de holidays](https://holidays.readthedocs.io/en/main/) distingue categorías;
Perú solo ofrece PUBLIC y no subdivisiones. No se asume cobertura de días no laborables
compensables, decretos extraordinarios ni festividades locales, ni que feriado implique cierre.
Se inspeccionó la implementación local de Perú y se verificaron mediante aserciones las
reglas históricas: 6 de agosto y 9 de diciembre desde 2022, 23 de julio desde 2023,
7 de junio desde 2024. La librería también incluye Domingo de Resurrección; se conserva su
clasificación sin presentarla como una revisión legal independiente. No se garantiza la
exhaustividad histórica de la librería ni se fabrican fechas adicionales.

{tabla_md(feriados_anuales)}

Los años extremos pueden estar incompletos en las observaciones; esta tabla cuenta los
feriados que la librería genera para el año entero. `feriados_peru.csv` conserva el detalle.

## Separación cronológica 80/20

N = **{len(alineados)}** objetivos Lima válidos. `n_train = floor(0.80 * N)` usando aritmética
entera. La frontera es común para todas las columnas. Sin shuffle ni semilla aleatoria.
El porcentaje se calcula sobre observaciones válidas de Lima, **no sobre días calendario**.

{tabla_md(resumen)}

Aserciones ejecutadas: fechas únicas y ascendentes; max(train) < min(test); conjuntos sin
fechas compartidas; tamaños suman N; columnas idénticas; ningún objetivo ausente; concatenar
train/test reconstruye exactamente la tabla. También se vuelven a leer los CSV exportados
y se comprueba la invariancia de los raw mediante SHA-256. El test se reserva para evaluación
final: los gráficos y tablas presentes son únicamente descriptivos.

![Lima: train/test](figures/lima_train_test.png)

![Regiones y cobertura](figures/regiones_cobertura.png)

## Próximos pasos y límites

La disponibilidad simultánea de las cotizaciones regionales **NO ha sido confirmada**.
La alineación del mismo día sirve para exploración. Antes de modelar se debe definir horizonte
y hora del pronóstico, comprobar tiempos de publicación y usar exclusivamente información
que ya estuviera disponible: nunca cotizaciones externas futuras. Diseñar después rezagos,
imputación y escalado solo con entrenamiento y disponibilidad temporal; acordar validación
interna dentro del entrenamiento. No hay modelos listos para entrenar en este avance.
Documentar establecimiento de Lima, moneda en fuente primaria, método de promedio y calendario
de publicación. No se incorporaron meteorología ni producción agrícola.

Versiones usadas: {json.dumps(versiones, ensure_ascii=False)}.
Comandos de reproducción en README.md. El notebook reutiliza funciones de src y muestra
explícitamente carga, auditoría, integración, calendario, descripción, separación y exportación.
'''
    (reportes/'informe_preparacion_canchan.md').write_text(texto, encoding='utf-8')


def ejecutar(root=ROOT):
    fuentes, metadatos = cargar_fuentes(root)
    auditoria, auditoria_precios, extremos, semanas = auditar(fuentes, metadatos)
    alineados, calendario = integrar(fuentes)
    alineados, feriados = agregar_calendario(alineados)
    train, test, resumen = separar_temporal(alineados)
    cobertura = describir_cobertura(alineados)
    exportar(root, fuentes, metadatos, auditoria, auditoria_precios, extremos, semanas,
             alineados, calendario, feriados, train, test, resumen, cobertura)
    return resumen


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    print(ejecutar(args.root).to_string(index=False))
