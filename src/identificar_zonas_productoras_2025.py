"""Audita SISAGRI 2025 para selección territorial; nunca alimenta modelos de precios."""
from pathlib import Path
import csv,hashlib,json,os,platform,re,unicodedata,importlib.metadata
os.environ.setdefault('MPLCONFIGDIR','/tmp/canchan-matplotlib')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/select/DATA_PERFIL_PRODUCTIVO/analisis_2025'
OUT=ROOT/'reports/zonas_productoras_2025'
DEPS=['AYACUCHO','HUANUCO','JUNIN']
NUM=['SIEMBRA','COSECHA','PRODUCCION','VERDE_ACTUAL','PRECIO_CHACRA']
REQUIRED=['AÑO','MES','COD_UBIGEO','DEPARTAMENTO','PROVINCIA','DISTRITO','COD_PRODUCTO','PRODUCTO']+NUM
KEY=['anio','mes','ubigeo','codigo_producto']
SOURCE_DOCS=[
 dict(titulo='Lineamientos metodológicos: Estadística agrícola (SIEA)',url='https://siea.midagri.gob.pe/portal/media/attachments/nosotros/lineamiento/ii_estadstica_agricola.pdf',
      evidencia='Contenido indexado: unidad de observación sector estadístico; página 56 describe consolidación F1 por sectores a F2 distrital y uso de SISAGRI.',
      limite='Marco metodológico general; no identifica la granularidad ni versión de esta exportación. Acceso directo al PDF agotó el tiempo; se consultó contenido indexado del dominio oficial.'),
 dict(titulo='Producción agrícola 2023–2024, Cusco (PNDA)',url='https://www.datosabiertos.gob.pe/dataset/producci%C3%B3n-agr%C3%ADcola-2023-2024-en-la-regi%C3%B3n-de-cusco-geragri/resource/95bcd85c-30d5-432d-afb6',
      evidencia='Catálogo indexado incluye los códigos 14040090000, 14040090103 y 14040090101.',
      limite='Otro territorio, periodo y exportación; no resuelve exclusividad de categorías ni unidades de nuestro CSV.'),
 dict(titulo='Información del usuario',url=None,evidencia='El usuario confirmó que no dispone de diccionario o documentación de la exportación.',limite='Unidad y significado de repeticiones sin confirmar.')]


def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFD',str(s).strip().upper()) if unicodedata.category(c)!='Mn')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=str)+'\n')
def save(df,name):df.to_csv(DATA/name,index=False,encoding='utf-8-sig')

def locate():
    paths=[p for p in (ROOT/'data').rglob('*') if p.is_file() and p.name.lower()=='sisagri.csv']
    if len(paths)!=1:raise ValueError(f'Se esperaba un SISAGRI.csv inequívoco, encontrados: {paths}')
    return paths[0]

def evidence():
    files=[]
    for folder in ['data','models','reports','notebooks','src']:
        files += [p for p in (ROOT/folder).rglob('*') if p.is_file() and not (p.is_relative_to(DATA) or p.is_relative_to(OUT)) and p.name not in ['identificar_zonas_productoras_2025.py','crear_notebook_zonas_2025.py','identificacion_zonas_productoras_2025.ipynb'] and p.suffix!='.pyc']
    files+=list(ROOT.rglob('main.tex'))+list(ROOT.rglob('referencias.bib'))
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}

def load():
    path=locate();raw=path.read_bytes();raw.decode('utf-8-sig',errors='strict')
    sample=raw[:16000].decode('utf-8-sig');dialect=csv.Sniffer().sniff(sample,delimiters=',;\t|')
    df=pd.read_csv(path,sep=dialect.delimiter,encoding='utf-8-sig',dtype=str,keep_default_na=False)
    assert df.columns.tolist()==REQUIRED
    meta=dict(archivo=str(path.relative_to(ROOT)),sha256=sha(path),bytes=len(raw),codificacion='UTF-8 con BOM' if raw.startswith(b'\xef\xbb\xbf') else 'UTF-8',separador=dialect.delimiter,filas=len(df),columnas=df.columns.tolist())
    # Fila CSV lógica de datos, contando encabezado como fila 1.
    df.insert(0,'fila_csv',np.arange(2,len(df)+2))
    df['anio']=pd.to_numeric(df['AÑO'].str.strip(),errors='coerce')
    df['departamento']=df.DEPARTAMENTO.map(norm);df['producto_normalizado']=df.PRODUCTO.map(norm)
    chosen=df.anio.eq(2025)&df.departamento.isin(DEPS)&df.producto_normalizado.str.contains(r'\bPAPA\b',regex=True)
    d=df.loc[chosen].copy()
    # No se rellena con ceros un código defectuoso: se marca para revisión.
    d['ubigeo']=d.COD_UBIGEO.str.strip();d['ubigeo_valido']=d.ubigeo.str.fullmatch(r'\d{6}')
    d['provincia']=d.PROVINCIA.map(norm);d['distrito']=d.DISTRITO.map(norm)
    d['mes']=pd.to_numeric(d.MES.str.strip(),errors='coerce');d['mes_valido']=d.mes.isin(range(1,13))
    d['codigo_producto']=d.COD_PRODUCTO.str.strip()
    for c in NUM:
        s=d[c].str.strip();v=pd.to_numeric(s,errors='coerce')
        d[c+'_vacio']=s.eq('');d[c+'_numero']=v
        d[c+'_problema_numerico']=~d[c+'_vacio']&~np.isfinite(v)
        d[c+'_negativo']=v.lt(0);d[c+'_cero']=v.eq(0)
    d['produccion_valida']=np.isfinite(d.PRODUCCION_numero)&~d.PRODUCCION_negativo&~d.PRODUCCION_vacio
    return d,meta

def select_70_resuelto(ranking,umbral=.70):
    """Solo para un ranking ya validado. Incluye cruce y TODOS los empates en frontera."""
    if not 0<umbral<=1:raise ValueError('El umbral debe estar en (0,1]')
    if ranking.empty or not ranking.estado_ranking.eq('VALIDADO').all():raise ValueError('Selección bloqueada: ranking no validado')
    output=[]
    for dep,g in ranking.groupby('departamento'):
        if not np.isfinite(g.produccion_anual).all() or (g.produccion_anual<0).any() or g.produccion_anual.sum()<=0:raise ValueError('Denominador no fiable')
        s=g.sort_values(['produccion_anual','ubigeo'],ascending=[False,True]).copy();total=s.produccion_anual.sum()
        s['participacion']=100*s.produccion_anual/total;s['porcentaje_acumulado']=s.participacion.cumsum()
        at=int(np.searchsorted(s.porcentaje_acumulado.to_numpy(),100*umbral,side='left'))
        at=min(at,len(s)-1);boundary=s.iloc[at].produccion_anual
        output.append(s[s.produccion_anual.ge(boundary)])
    return pd.concat(output,ignore_index=True)

def run(umbral=.70):
    for p in [DATA,OUT]:p.mkdir(parents=True,exist_ok=True)
    if not 0<umbral<=1:raise ValueError('Umbral inválido')
    previous=evidence();d,meta=load();js(OUT/'estructura_origen.json',meta)
    js(OUT/'documentacion_consultada.json',SOURCE_DOCS)
    js(OUT/'configuracion.json',dict(anio=2025,departamentos=DEPS,filtro_producto='PAPA palabra completa, nombres sin tildes y mayúsculas',umbral=umbral,empates='Incluir todos los distritos con la misma producción que el distrito que cruza el umbral; ubigeo ordena solo la presentación',unidad_produccion_confirmada=False,unidad_registro_resuelta=False,agregacion_categorias_resuelta=False,uso='selección territorial; excluido del modelo de precios',fuente=meta))
    assert d.anio.eq(2025).all() and set(d.departamento)==set(DEPS)
    save(d[['fila_csv']+REQUIRED],'registros_papa_2025.csv')
    invalid=d[~d.ubigeo_valido|~d.mes_valido|d.codigo_producto.eq('')]
    save(invalid,'identificadores_invalidos.csv')
    quality=[]
    for dep,g in d.groupby('departamento'):
        for c in NUM:
            quality.append(dict(departamento=dep,variable=c,registros=len(g),vacios=int(g[c+'_vacio'].sum()),problemas_numericos=int(g[c+'_problema_numerico'].sum()),negativos=int(g[c+'_negativo'].sum()),ceros_explicitos=int(g[c+'_cero'].sum())))
    save(pd.DataFrame(quality),'calidad_numerica.csv')
    # No se borra ni suma ninguna clave repetida, aunque todas sus producciones coincidan.
    groups=d.groupby(KEY,dropna=False).agg(registros=('fila_csv','size'),producciones_distintas=('PRODUCCION_numero',lambda x:x.nunique(dropna=False)),
        produccion_min=('PRODUCCION_numero','min'),produccion_max=('PRODUCCION_numero','max'),filas_csv=('fila_csv',lambda x:'|'.join(map(str,x))))
    duplicated=groups[groups.registros.gt(1)].reset_index();save(duplicated,'claves_repetidas.csv')
    conflict=d.merge(duplicated[KEY],on=KEY,how='inner');save(conflict[['fila_csv']+REQUIRED],'registros_conflictivos.csv')
    exact=d[d.duplicated(REQUIRED,keep=False)];save(exact[['fila_csv']+REQUIRED],'duplicados_exactos.csv')
    # Comprobar correspondencia ubigeo-nombre y producto-código.
    location=d.groupby('ubigeo').agg(departamentos=('departamento','nunique'),provincias=('provincia','nunique'),distritos=('distrito','nunique')).reset_index()
    save(location,'consistencia_ubigeo.csv')
    products=d.groupby(['departamento','codigo_producto','producto_normalizado']).agg(registros=('fila_csv','size'),distritos=('ubigeo','nunique'),meses=('mes','nunique')).reset_index()
    save(products,'catalogo_productos_2025.csv')
    # Cobertura distrito-mes para TODOS los distritos observados en 2025, 12 meses esperados.
    monthly=d.groupby(['departamento','provincia','distrito','ubigeo','mes']).agg(registros=('fila_csv','size'),
        registros_produccion_informada=('produccion_valida','sum'),ceros_explicitos=('PRODUCCION_cero','sum'),
        vacios_produccion=('PRODUCCION_vacio','sum'),problemas_numericos=('PRODUCCION_problema_numerico','sum'),
        negativos=('PRODUCCION_negativo','sum'),categorias=('codigo_producto','nunique'))
    districts=d[['departamento','provincia','distrito','ubigeo']].drop_duplicates()
    grid=districts.merge(pd.DataFrame({'mes':range(1,13)}),how='cross').merge(monthly.reset_index(),on=['departamento','provincia','distrito','ubigeo','mes'],how='left')
    grid['registro_ausente']=grid.registros.isna();grid['produccion_informada']=grid.registros_produccion_informada.gt(0)
    grid['estado_mes']=np.select([grid.registro_ausente,~grid.produccion_informada,grid.ceros_explicitos.eq(grid.registros)],['REGISTRO_AUSENTE','SIN_PRODUCCION_VALIDA','SOLO_CEROS_EXPLICITOS'],default='CON_VALORES_INFORMADOS')
    save(grid,'cobertura_distrito_mes.csv')
    conflict_per_district=conflict.groupby('ubigeo').size()
    rankrows=[]
    for key,g in grid.groupby(['departamento','provincia','distrito','ubigeo'],sort=True):
        meta_row=dict(zip(['departamento','provincia','distrito','ubigeo'],key))
        missing=g.loc[g.registro_ausente,'mes'].astype(int).tolist()
        rankrows.append(dict(**meta_row,produccion_anual=np.nan,participacion=np.nan,porcentaje_acumulado=np.nan,
            meses_con_produccion_informada=int(g.produccion_informada.sum()),meses_con_registro=int((~g.registro_ausente).sum()),meses_sin_registro='|'.join(map(str,missing)),
            filas_claves_repetidas=int(conflict_per_district.get(key[-1],0)),rango_regional=np.nan,
            estado_ranking='PENDIENTE',motivo='Unidad de registro/categorías no resueltas; denominador regional no fiable'+('; meses ausentes' if missing else '')))
    ranking=pd.DataFrame(rankrows);save(ranking,'ranking_distritos_papa_2025.csv')
    # Departamentos con 12 meses no equivalen a distritos completos.
    dep_rows=[]
    for dep,g in d.groupby('departamento'):
        cov=ranking[ranking.departamento.eq(dep)];rep=conflict[conflict.departamento.eq(dep)]
        dep_rows.append(dict(departamento=dep,registros=len(g),meses_con_registro=g.mes.nunique(),distritos=cov.ubigeo.nunique(),
            distritos_12_meses=int(cov.meses_con_produccion_informada.eq(12).sum()),distritos_incompletos=int(cov.meses_con_produccion_informada.lt(12).sum()),
            meses_distrito_ausentes=int(grid[grid.departamento.eq(dep)].registro_ausente.sum()),filas_en_claves_repetidas=len(rep),distritos_con_claves_repetidas=rep.ubigeo.nunique(),
            produccion_regional=np.nan,denominador_fiable=False,estado_seleccion='PENDIENTE'))
    regional=pd.DataFrame(dep_rows);save(regional,'diagnostico_departamentos.csv')
    dep_month=d.groupby(['departamento','mes']).agg(registros=('fila_csv','size'),distritos=('ubigeo','nunique'),registros_produccion_informada=('produccion_valida','sum')).reset_index();save(dep_month,'cobertura_departamento_mes.csv')
    # Coincidencia de categorías por distrito-mes: no prueba que sean aditivas.
    overlap=d.groupby(['departamento','ubigeo','mes']).codigo_producto.agg(lambda s:'|'.join(sorted(set(s)))).reset_index(name='codigos_presentes')
    overlap['categorias']=overlap.codigos_presentes.str.count(r'\|')+1;save(overlap,'coexistencia_categorias.csv')
    # Meses ausentes por categoría observada: no se supone que una categoría nunca vista sea cero.
    cat_base=d[['departamento','provincia','distrito','ubigeo','codigo_producto']].drop_duplicates()
    cat_month=d.groupby(['ubigeo','codigo_producto','mes']).agg(registros=('fila_csv','size'),registros_produccion_valida=('produccion_valida','sum'),ceros_explicitos=('PRODUCCION_cero','sum')).reset_index()
    cat_grid=cat_base.merge(pd.DataFrame({'mes':range(1,13)}),how='cross').merge(cat_month,on=['ubigeo','codigo_producto','mes'],how='left')
    cat_grid['registro_ausente']=cat_grid.registros.isna()
    cat_grid['clave_repetida']=cat_grid.registros.gt(1)
    save(cat_grid,'cobertura_distrito_producto_mes.csv')
    # Descripción por categoría: solo se suman meses de una clave ÚNICA, nunca categorías entre sí.
    cat_rows=[]
    for key,g in d.groupby(['departamento','provincia','distrito','ubigeo','codigo_producto','producto_normalizado']):
        meta_row=dict(zip(['departamento','provincia','distrito','ubigeo','codigo_producto','producto'],key))
        duplicate=g.duplicated(KEY,keep=False).any();all_valid=g.produccion_valida.all();months=g.loc[g.produccion_valida,'mes'].nunique()
        observed=g.PRODUCCION_numero.sum(min_count=1) if not duplicate and all_valid else np.nan
        annual=observed if months==12 else np.nan
        cat_rows.append(dict(**meta_row,meses_con_produccion_informada=months,clave_repetida=bool(duplicate),
            suma_meses_informados_categoria=observed,produccion_anual_categoria=annual,
            estado='SIN_AGREGAR_CLAVES_REPETIDAS' if duplicate else ('CATEGORIA_12_MESES_UNIDAD_NO_CONFIRMADA' if months==12 else 'SUMA_PARCIAL_NO_ANUAL'),
            unidad='no confirmada para este CSV',uso='descriptivo; no total de papa ni denominador regional'))
    categories=pd.DataFrame(cat_rows);save(categories,'produccion_por_categoria_descriptiva.csv')
    # Gráficos diagnósticos: máximo individual, NO suma de filas ambiguas ni ranking anual.
    peaks=d.groupby(['departamento','provincia','distrito','ubigeo']).PRODUCCION_numero.max().reset_index(name='maximo_registro_individual')
    save(peaks,'maximos_individuales_diagnostico.csv')
    fig,axes=plt.subplots(1,3,figsize=(16,6),constrained_layout=True)
    for ax,dep in zip(axes,DEPS):
        sub=peaks[peaks.departamento.eq(dep)].sort_values(['maximo_registro_individual','ubigeo'],ascending=[False,True]).head(10).sort_values('maximo_registro_individual')
        ax.barh(sub.distrito+' ['+sub.ubigeo+']',sub.maximo_registro_individual,color='#497c9c')
        ax.set(title=dep,xlabel='Máximo de una fila de PRODUCCION\n(unidad del CSV sin confirmar)')
    fig.suptitle('2025 · Diagnóstico provisional: mayores registros individuales\nNO es producción anual, ranking anual ni selección territorial',fontsize=13)
    fig.savefig(OUT/'barras_diagnostico_2025.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
    for ax,dep in zip(axes,DEPS):
        cov=ranking[ranking.departamento.eq(dep)].sort_values(['meses_con_produccion_informada','ubigeo'])
        matrix=grid[grid.departamento.eq(dep)].pivot(index='ubigeo',columns='mes',values='produccion_informada').loc[cov.ubigeo]
        ax.imshow(matrix.to_numpy(int),aspect='auto',cmap='Blues',vmin=0,vmax=1,interpolation='nearest')
        ax.set(title=f'{dep}: {len(cov)} distritos',xlabel='Mes de 2025',ylabel='Distritos (ordenados por cobertura)');ax.set_xticks(range(12),range(1,13));ax.set_yticks([])
    fig.suptitle('Cobertura distrital: azul = al menos una producción informada; blanco = ninguna\nUna categoría informada no acredita totalidad de categorías o sectores')
    fig.savefig(OUT/'cobertura_mensual_distritos_2025.png',dpi=150);plt.close(fig)
    # No se materializa zonas_seleccionadas...: no hay selección defendible.
    selected=pd.DataFrame(columns=['departamento','provincia','distrito','ubigeo','produccion_anual','participacion','porcentaje_acumulado','meses_con_produccion_informada'])
    assert not (DATA/'zonas_seleccionadas_papa_2025.csv').exists(),'Existe una selección previa que debe auditarse antes de continuar'
    summary=dict(estado='DIAGNOSTICO_COMPLETO_SELECCION_PENDIENTE',filas_filtradas=len(d),distritos=len(ranking),
        registros_exactos_duplicados=len(exact),filas_en_claves_repetidas=len(conflict),claves_repetidas=len(duplicated),
        claves_repetidas_produccion_distinta=int(duplicated.producciones_distintas.gt(1).sum()),
        produccion_vacios=int(d.PRODUCCION_vacio.sum()),produccion_ceros=int(d.PRODUCCION_cero.sum()),
        produccion_problemas_numericos=int(d.PRODUCCION_problema_numerico.sum()),produccion_negativos=int(d.PRODUCCION_negativo.sum()),
        distritos_12_meses=int(ranking.meses_con_produccion_informada.eq(12).sum()),
        distritos_incompletos=int(ranking.meses_con_produccion_informada.lt(12).sum()),
        identificadores_invalidos=len(invalid),umbral=umbral,zonas_seleccionadas=0,
        pendientes=['Identificador de sector/subdivisión o versión de registro y regla documental para claves repetidas',
                    'Catálogo que establezca exclusividad/jerarquía entre papa total, color, mejorada y nativa',
                    'Unidad de PRODUCCION y procedencia de esta exportación',
                    'Completar o documentar meses ausentes sin convertirlos en cero; confirmar universo distrital de referencia'])
    js(OUT/'resumen.json',summary)
    assert d.ubigeo.str.fullmatch(r'\d{6}').all() and d.mes.isin(range(1,13)).all()
    assert len(grid)==12*len(ranking)
    assert ranking.produccion_anual.isna().all() and ranking.participacion.isna().all()
    assert sum(regional.registros)==len(d)
    assert categories.loc[categories.clave_repetida,'suma_meses_informados_categoria'].isna().all()
    # Verificación del umbral SOLO con ejemplo artificial de control (no son resultados SISAGRI).
    example=pd.DataFrame({'departamento':['CONTROL']*4,'ubigeo':['000001','000002','000003','000004'],'produccion_anual':[40,30,30,0],'estado_ranking':['VALIDADO']*4})
    assert len(select_70_resuelto(example,.70))==3 # empate en 30: se incluyen ambos.
    try:select_70_resuelto(ranking,umbral)
    except ValueError:pass
    else:raise AssertionError('Se permitió seleccionar con ranking pendiente')
    assert evidence()==previous,'Se modificó una entrada o experimento previo'
    js(OUT/'verificacion.json',dict(origen_sha256_antes=meta['sha256'],origen_sha256_despues=sha(locate()),archivos_anteriores_verificados=len(previous),archivos_anteriores_intactos=True,
        solo_2025=True,ubigeo_seis_digitos=True,grilla_distrital_12_meses=True,conflictos_sin_sumar=True,seleccion_bloqueada_correctamente=True,
        prueba_umbral_y_empates='Ejemplo artificial explícito de control aprobado; no usado como resultado',
        versiones={m:importlib.metadata.version(m) for m in ['pandas','numpy','matplotlib','nbformat','nbclient','ipykernel']},python=platform.python_version(),codigo_sha256=sha(Path(__file__))))
    report(summary,regional)
    return dict(datos=d,ranking=ranking,regional=regional,categorias=categories,seleccionadas=selected,resumen=summary)

def report(s,regional):
    rows='\n'.join('| '+' | '.join(map(str,row))+' |' for row in regional[['departamento','registros','distritos','distritos_12_meses','distritos_incompletos','filas_en_claves_repetidas']].itertuples(index=False,name=None))
    text=f'''# Papa 2025: diagnóstico territorial y selección pendiente

Se analizaron exclusivamente **{s['filas_filtradas']:,} registros de 2025**, {s['distritos']} distritos,
de Ayacucho, Huánuco y Junín en data/select/DATA_PERFIL_PRODUCTIVO/SISAGRI.csv.
El archivo actual contiene 113.374 registros (es la extracción previa de papa en esas regiones,
no el CSV nacional de 4.408.554 filas). UTF-8 con BOM, separador coma, 13 columnas.
Ubigeo leído como texto de seis dígitos; nombres normalizados sin tildes para filtrar.
No se modificó el original ni los experimentos de precios; esto no es entrada del modelo de precios.

| Departamento | Registros 2025 | Distritos | Distritos con 12 meses | Incompletos | Filas en claves repetidas |
|---|---:|---:|---:|---:|---:|
{rows}

## Por qué no se calcula el ranking anual ni el 70 %

Hay {s['claves_repetidas']} claves repetidas año–mes–ubigeo–código de producto,
que afectan {s['filas_en_claves_repetidas']} filas. En {s['claves_repetidas_produccion_distinta']}
claves la producción difiere. Todas estas repeticiones aparecen en Ayacucho; no hay
filas idénticas completas. No se sumaron, eliminaron ni eligió una versión.
El CSV no trae identificadores de sector, subdivisión, corte o revisión para resolverlas.

Se consultaron los [lineamientos agrícolas SIEA](https://siea.midagri.gob.pe/portal/media/attachments/nosotros/lineamiento/ii_estadstica_agricola.pdf):
el contenido indexado describe información por sector estadístico y su consolidación distrital.
Eso hace plausible una subdivisión omitida, pero **no demuestra que estas filas sean sectores
aditivos**. Se requiere el diccionario/manual de esta exportación; el usuario indicó no tenerlo.
El [catálogo oficial de otro conjunto regional](https://www.datosabiertos.gob.pe/dataset/producci%C3%B3n-agr%C3%ADcola-2023-2024-en-la-regi%C3%B3n-de-cusco-geragri/resource/95bcd85c-30d5-432d-afb6)
contiene códigos semejantes, pero no resuelve esta unidad de registro.

También coexisten categorías papa total, color, mejorada y nativa. No se supone que sean
mutuamente excluyentes ni se suman categorías potencialmente solapadas. En Huánuco y
Junín no hay claves repetidas, pero esa relación entre categorías sigue sin acreditarse.
**La unidad de PRODUCCION no está confirmada para esta exportación**; no se etiqueta en
toneladas solo por semejanza con otros reportes. No se inventa una conversión.

Los tres departamentos tienen doce meses con registros, pero solo {s['distritos_12_meses']}
de {s['distritos']} distritos tienen producción informada en los doce meses (al menos
una categoría por mes, sin asegurar todas las categorías/sectores).
{s['distritos_incompletos']} distritos tienen meses sin registro. Esa ausencia no se
interpreta como producción cero ni se imputa. El universo distrital conocido se limita
a distritos observados en este CSV en 2025; distritos nunca presentes no se pueden detectar
sin un padrón externo. La cobertura distrito–mes–categoría se conserva descriptivamente.

PRODUCCION contiene {s['produccion_vacios']} vacíos explícitos,
{s['produccion_problemas_numericos']} problemas numéricos,
{s['produccion_negativos']} negativos y {s['produccion_ceros']} ceros explícitos.
Los ceros sí cuentan como informados. Los meses sin registro se enumeran aparte.
El diagnóstico de las otras cuatro variables está en calidad_numerica.csv.

## Entregables interpretables

- notebooks/identificacion_zonas_productoras_2025.ipynb: análisis ejecutado.
- analisis_2025/ranking_distritos_papa_2025.csv: inventario auditado de los {s['distritos']}
  distritos, **sin puestos, producción anual, participación ni acumulados**, todos pendientes;
  orden alfabético, no ranking de producción. Evita dar precisión aparente a totales no defendibles.
- produccion_por_categoria_descriptiva.csv: sumas solo dentro de una misma categoría y
  sin claves repetidas; con menos de 12 meses se llaman sumas parciales, nunca anuales.
  Una categoría de 12 meses no constituye papa total ni un denominador regional.
- claves_repetidas.csv y registros_conflictivos.csv: claves y filas originales con trazabilidad.
- cobertura_distrito_mes.csv, cobertura_distrito_producto_mes.csv, cobertura_departamento_mes.csv
  y diagnostico_departamentos.csv.
- catalogo_productos_2025.csv y coexistencia_categorias.csv: categorías a aclarar.

**No se crea zonas_seleccionadas_papa_2025.csv**, porque la selección no está justificada.
La tabla final del notebook conserva las ocho columnas solicitadas y está vacía, con estado
pendiente explicado. El gráfico de barras ordena por máximo de un registro individual,
**no por producción anual**: es un diagnóstico provisional sin suma de filas ambiguas y
no identifica de manera concluyente los principales productores. El mapa de cobertura muestra
cada distrito, sin inventar coordenadas. No se descarga clima ni se utilizan capitales o plazas.

## Criterio preparado, aún no aplicado

Umbral configurable {100*s['umbral']:.0f} % por departamento: con datos resueltos, sumar los doce meses
sin solapamientos, ordenar producción anual descendente e incluir el distrito que cruza el umbral.
Se incluyen todos los empates en la producción de ese distrito; ubigeo ordena solo la presentación.
El 70 % es una decisión metodológica, no una exigencia del MIDAGRI. La función exige un ranking
validado y falla ante el actual pendiente. No se fija una cantidad de distritos ni se ajusta el umbral
para obtener un resultado. No se calculan porcentajes con denominadores no fiables.

**Papa total, no específicamente Canchán:** el producto agrupa papas mejoradas y nativas;
la mezcla de categorías requiere aclaración. La selección territorial se basaría exclusivamente
en 2025; usarla para obtener clima desde 2015 supone representatividad histórica que este análisis
no demuestra. Antes de seleccionar faltan documentación de granularidad, clasificación de cultivos,
unidades y cobertura completa. No se puede afirmar qué distritos acumulan el 70 % regional.

## Reproducir

```bash
MPLCONFIGDIR=/tmp/canchan-matplotlib .venv/bin/python src/identificar_zonas_productoras_2025.py
.venv/bin/python src/crear_notebook_zonas_2025.py
```

El segundo comando crea y ejecuta el notebook; su primera celda de análisis vuelve a ejecutar
el código auditado. No requiere red: las fuentes documentales consultadas y sus límites están
registrados en documentacion_consultada.json. Hash del origen y verificaciones guardados.
'''
    (OUT/'diagnostico.md').write_text(text)

if __name__=='__main__':
    result=run();print(json.dumps(result['resumen'],indent=2,ensure_ascii=False))
