"""Crea y ejecuta el notebook de identificación territorial 2025."""
from pathlib import Path
import os,sys
os.environ.setdefault('MPLCONFIGDIR','/tmp/canchan-matplotlib')
os.environ.setdefault('IPYTHONDIR','/tmp/canchan-zonas-ipython')
os.environ.setdefault('JUPYTER_RUNTIME_DIR','/tmp/canchan-zonas-jupyter')
import nbformat as nb
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec
ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'notebooks/identificacion_zonas_productoras_2025.ipynb'
cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s))
def code(s):cells.append(nb.v4.new_code_cell(s))
md('''# Identificación de zonas productoras de papa · 2025

**Ayacucho, Huánuco y Junín.** Se audita SISAGRI para seleccionar posteriormente zonas de clima, sin usarlo como entrada de los modelos de precios. Solo se analizan registros de **2025**. El CSV original y los experimentos de precios se conservan.

La selección está condicionada a resolver la unidad de registro, categorías, unidades y cobertura. No se suman ni eliminan automáticamente claves repetidas. Este notebook ejecuta el análisis, guarda los CSV y gráficos y verifica el hash de los archivos anteriores.''')
code("""from pathlib import Path
import sys,json
ROOT=Path.cwd()
if not (ROOT/'src').exists(): ROOT=ROOT.parent
sys.path.insert(0,str(ROOT/'src'))
import pandas as pd
from IPython.display import display,Markdown,Image
from identificar_zonas_productoras_2025 import run,DATA,OUT,select_70_resuelto
UMBRAL=0.70 # decisión metodológica configurable, no una exigencia MIDAGRI
resultado=run(umbral=UMBRAL)
d=resultado['datos']; ranking=resultado['ranking']; seleccionadas=resultado['seleccionadas']
print('Estado:',resultado['resumen']['estado'])
print('Se ejecutó el análisis con registros de 2025; no se descargó clima.')""")
md('''## 1. Archivo, estructura y filtrado

El archivo localizado se llama `SISAGRI.csv` (mayúsculas). Se identifica codificación y separador antes de cargar. Las 13 columnas se leen como texto para preservar códigos; vacíos originales no se convierten en cero. El archivo actual es la extracción previa de papa y tres regiones, no el SISAGRI nacional original. El filtrado se vuelve a comprobar, con nombres sin tildes y mayúsculas y PAPA como palabra completa para excluir papaya.

`COD_UBIGEO` conserva seis dígitos. Códigos defectuosos se marcarían, sin inventar ceros. Se conserva la fila lógica del CSV para rastrear conflictos.''')
code("""display(pd.read_json(OUT/'estructura_origen.json',typ='series'))
display(d[['fila_csv','AÑO','MES','COD_UBIGEO','DEPARTAMENTO','PROVINCIA','DISTRITO','COD_PRODUCTO','PRODUCTO','PRODUCCION']].head(10))
assert d.anio.eq(2025).all()
assert d.ubigeo.str.fullmatch(r'[0-9]{6}').all()
print('Filas 2025:',len(d),'· Distritos observados:',d.ubigeo.nunique())
print('Años usados:',d.anio.unique().tolist())
display(pd.read_csv(DATA/'identificadores_invalidos.csv',dtype=str))""")
md('''## 2. Cobertura y calidad por departamento y distrito

Se distingue: valor vacío, valor no numérico, negativo, cero informado y ausencia de registro. Un cero numérico sí cuenta como producción informada; un mes sin fila no es cero. No se imputa producción.

Se construye una cuadrícula de doce meses por distrito **observado en 2025**, además de otra por distrito–categoría. No se conoce el padrón completo de distritos ni los que nunca aparecen. Tener doce meses regionales no acredita cobertura distrital. Un mes con al menos una categoría informada tampoco demuestra que estén todas las categorías o sectores.''')
code("""display(resultado['regional'])
calidad=pd.read_csv(DATA/'calidad_numerica.csv')
display(calidad)
cobertura=pd.read_csv(DATA/'cobertura_distrito_mes.csv',dtype={'ubigeo':str})
display(cobertura[cobertura.registro_ausente].head(20))
display(ranking.groupby('departamento').meses_con_produccion_informada.value_counts().rename('distritos').to_frame())
display(pd.read_csv(DATA/'cobertura_departamento_mes.csv'))
display(Image(filename=str(OUT/'cobertura_mensual_distritos_2025.png')))""")
md('''## 3. Claves repetidas y relación entre categorías

La clave investigada es año–mes–ubigeo–código de producto. Una fila repetida en esa clave no es necesariamente una copia exacta: puede ser una subdivisión, revisión o dato duplicado. Se conservan todas las filas; **no se suman, deduplican ni se elige máximo o última versión** para construir producción mensual.

El archivo también mezcla papa total y categorías color, mejorada y nativa. No está acreditado que sean mutuamente excluyentes. No se suman unas con otras para fabricar papa total ni se descarta una categoría por su nombre.''')
code("""resumen=resultado['resumen']
print('Claves repetidas:',resumen['claves_repetidas'])
print('Filas afectadas:',resumen['filas_en_claves_repetidas'])
print('Claves con producciones distintas:',resumen['claves_repetidas_produccion_distinta'])
print('Filas idénticas completas:',resumen['registros_exactos_duplicados'])
claves=pd.read_csv(DATA/'claves_repetidas.csv',dtype={'ubigeo':str,'codigo_producto':str})
display(claves[claves.producciones_distintas.gt(1)].head(12))
conflictos=pd.read_csv(DATA/'registros_conflictivos.csv',dtype=str)
ejemplo=conflictos[(conflictos.COD_UBIGEO=='050102') & (conflictos.MES=='05')]
display(ejemplo[['fila_csv','AÑO','MES','COD_UBIGEO','COD_PRODUCTO','PRODUCTO','PRODUCCION','VERDE_ACTUAL']])
display(pd.read_csv(DATA/'catalogo_productos_2025.csv',dtype={'codigo_producto':str}))
display(pd.read_csv(DATA/'coexistencia_categorias.csv',dtype={'ubigeo':str}).head(12))""")
md('''## 4. Documentación y unidades

Se buscaron diccionario y documentación local, sin encontrar un diccionario de esta exportación; el usuario confirmó que no dispone de él. También se consultó contenido indexado de fuentes oficiales, cuyos enlaces y límites se guardan abajo.

Los lineamientos SIEA describen recolección por sector estadístico y consolidación distrital. Esto **no prueba** que las repeticiones del CSV sean sectores aditivos: faltan identificadores de subdivisión o revisión y la definición del extracto. Tampoco se confirmó la unidad exacta de `PRODUCCION` para este archivo; no se asume toneladas ni se aplica conversión.

En Huánuco y Junín no aparecen claves repetidas, pero sigue sin resolverse la composición de papa total y la cobertura distrital incompleta. Por eso no hay denominadores regionales definitivos en ninguno de los tres departamentos.''')
code("""display(pd.DataFrame(json.loads((OUT/'documentacion_consultada.json').read_text())))
display(pd.DataFrame({'pendiente':resumen['pendientes']}))""")
md('''## 5. Resultados descriptivos permitidos y archivo de ranking pendiente

`ranking_distritos_papa_2025.csv` se entrega como **inventario auditado sin puestos ni totales anuales**: producción anual, participación y acumulado quedan ausentes y el estado es PENDIENTE. Su orden es alfabético, no de producción. No se presenta una suma parcial como producción anual.

Como resultado independiente, se describen las categorías por separado: se suman sus meses únicamente si no hay claves repetidas y todos los valores informados son válidos. Con menos de doce meses la suma se identifica como parcial; con doce meses corresponde solo a esa categoría, nunca automáticamente a papa total. Estas sumas no se usan para porcentajes ni selección territorial.''')
code("""display(ranking.head(20))
print('Filas del inventario:',len(ranking))
assert ranking.produccion_anual.isna().all() and ranking.participacion.isna().all()
categorias=resultado['categorias']
display(categorias.estado.value_counts().rename('distrito-categoría').to_frame())
display(categorias[categorias.estado.eq('SUMA_PARCIAL_NO_ANUAL')].head(10))
display(categorias[categorias.estado.eq('CATEGORIA_12_MESES_UNIDAD_NO_CONFIRMADA')].head(10))
assert categorias.loc[categorias.clave_repetida,'suma_meses_informados_categoria'].isna().all()""")
md('''## 6. Barras por departamento: diagnóstico provisional

No es posible graficar los principales distritos **por producción anual** sin resolver los conflictos. El gráfico siguiente muestra los diez distritos con mayor valor en **una fila individual** por departamento; no suma filas repetidas ni categorías. Es un indicador descriptivo para revisar registros, no un ranking anual ni una lista de zonas seleccionadas. La unidad del eje conserva el valor del CSV, sin asumir toneladas.''')
code("""display(Image(filename=str(OUT/'barras_diagnostico_2025.png')))""")
md('''## 7. Criterio del 70 % y tabla final

Una vez validada la producción anual y el denominador regional, se ordenará de mayor a menor dentro de cada departamento, incluyendo el distrito que cruce el 70 %. En caso de empate en esa frontera se incluirán **todos los distritos empatados**; el ubigeo solo ordena su presentación. El umbral es configurable y no una exigencia del MIDAGRI.

El criterio no se aplica a los datos actuales. No se fija una cantidad de distritos, no se cambia el umbral y no se genera `zonas_seleccionadas_papa_2025.csv`. La tabla final tiene las columnas solicitadas y está vacía porque la selección está pendiente, no porque se haya demostrado ausencia de productores.''')
code("""print('Umbral configurado:',100*UMBRAL,'%')
try:
    select_70_resuelto(ranking,UMBRAL)
except ValueError as exc:
    print('Control correcto:',exc)
display(seleccionadas)
display(resultado['regional'][['departamento','distritos','distritos_12_meses','distritos_incompletos','denominador_fiable','estado_seleccion']])
assert not (DATA/'zonas_seleccionadas_papa_2025.csv').exists()""")
md('''## 8. Verificación, límites y reproducción

El producto agrupa papas mejoradas y nativas: este análisis territorial se refiere a **papa total, no específicamente Canchán**, una vez resuelta su clasificación. La selección usaría solo 2025; extrapolarla para obtener clima desde 2015 supone representatividad histórica que aquí no se demuestra.

No se inventan coordenadas, no se adoptan plazas o capitales distritales ni se descarga meteorología. No se usa este CSV como entrada del modelo de precios. El código comprueba año, códigos, cobertura, bloqueo de selección y hashes. Una comprobación artificial del umbral y empates valida únicamente la función; no es un resultado SISAGRI.

Código reproducible: `src/identificar_zonas_productoras_2025.py`. CSV: `data/select/DATA_PERFIL_PRODUCTIVO/analisis_2025/`. Diagnóstico y figuras: `reports/zonas_productoras_2025/`. Para ejecutar otra vez este notebook con el entorno del proyecto: `.venv/bin/python src/crear_notebook_zonas_2025.py`.''')
code("""display(pd.read_json(OUT/'verificacion.json',typ='series'))
print((OUT/'diagnostico.md').read_text())""")
n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python proyecto','language':'python','name':'python3'}})
nb.write(n,path)
km=KernelManager(kernel_name='python3',transport='ipc',ip='/tmp/canchan-zonas-ipc-'+str(os.getpid()))
km._kernel_spec=KernelSpec(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Zonas productoras 2025',language='python')
client=NotebookClient(n,timeout=180,startup_timeout=30,km=km,resources={'metadata':{'path':str(ROOT)}})
client.on_cell_executed=lambda cell,cell_index,execute_reply:print('Celda ejecutada',cell_index,flush=True)
try:client.execute()
finally:
    if km.has_kernel:km.shutdown_kernel(now=True)
nb.write(n,path)
print('Notebook ejecutado:',path)
