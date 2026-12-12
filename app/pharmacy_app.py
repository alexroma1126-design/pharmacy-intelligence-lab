from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'results' / 'tables'
FIGURES = ROOT / 'results' / 'figures'
FINAL = TABLES / 'final'
ORDER = ROOT / 'entrega' / 'pedidos.csv'

st.set_page_config(page_title='Pharmacy Intelligence Lab', page_icon='💊', layout='wide')
st.markdown('''<style>
[data-testid="stMetric"] {border:1px solid #aab7c533; border-radius:12px; padding:12px;}
[data-testid="stMetricValue"] {font-size:1.65rem;}
.block-container {padding-top:2rem; max-width:1500px;}
[data-testid="stMarkdownContainer"] p {line-height:1.62;}
.katex-display {overflow-x:auto; overflow-y:hidden; padding:0.3rem 0;}
</style>''', unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def csv(path, modified, limit=None):
    return pd.read_csv(path, nrows=limit)

def load(path, limit=None):
    return csv(str(path), path.stat().st_mtime_ns, limit)

def usd(value):
    return f'${value:,.2f}'

def formula(title, eq, variables, interpretation, example=None, note=None):
    st.subheader(title)
    st.latex(eq)
    st.markdown("**Variables y parámetros**")
    st.markdown("\n\n".join(f"${symbol}$ — {meaning}" for symbol, meaning in variables))
    st.markdown("**Interpretación**")
    st.markdown(interpretation)
    if example:
        st.markdown("**Ejemplo numérico**")
        st.markdown(example)
    if note:
        st.caption(note)
    st.markdown("---")

ALIASES = {1:['audit','auditoria','baseline'],2:['eda'],4:['statistical','statistics','estadistica'],5:['machine_learning','ml'],6:['deep_learning','neural'],7:['ensembles'],8:['uncertainty'],9:['optimization_global'],10:['optimization_product'],11:['final']}

def discover(phase, roots, suffixes):
    files = sorted({p for root in roots if root.exists() for p in root.rglob('*') if p.is_file() and p.suffix.lower() in suffixes})
    matched = [p for p in files if p.name.startswith(f'{phase:02d}_')]
    if matched:
        return matched
    return [p for p in files if any(a in [x.lower() for x in p.parts] for a in ALIASES.get(phase, []))]

def evidence(phase):
    roots = [TABLES] + ([ROOT/'data'/'processed'] if phase == 3 else [])
    tables = discover(phase, roots, {'.csv'})
    figures = discover(phase, [FIGURES], {'.png','.jpg','.jpeg','.webp'})
    with st.expander('Tablas científicas', expanded=False):
        if tables:
            p = st.selectbox('Tabla', tables, format_func=lambda p: str(p.relative_to(ROOT)), key=f'table_{phase}')
            frame = load(p, 500)
            st.caption('Vista de hasta 500 filas. El archivo fuente permanece intacto.')
            st.dataframe(frame, width="stretch", hide_index=True)
        else:
            st.info('No se encontraron tablas con el prefijo o directorio de esta fase.')
    if figures:
        p = st.selectbox('Figura', figures, format_func=lambda p: p.stem, key=f'fig_{phase}')
        st.image(str(p), width="stretch")
    else:
        st.caption('No se encontraron figuras de esta fase.')

if not (FINAL/'11_manifest.json').exists():
    st.error('Ejecuta primero la fase 11 desde la raíz del proyecto.')
    st.stop()

m = json.loads((FINAL/'11_manifest.json').read_text(encoding='utf-8-sig'))
required = ['11_detalle_temporal','11_pedido_detallado','11_evaluacion_temporal','11_pedido_por_horizonte','11_parte4_comparacion','11_parte4_factores']
missing = [name for name in required if not (FINAL/f'{name}.csv').exists()]
if missing:
    st.error('Faltan tablas: '+', '.join(missing))
    st.stop()

def final_table(name):
    return load(FINAL/f'{name}.csv')

history = final_table('11_detalle_temporal')
detail = final_table('11_pedido_detallado')
by_h = final_table('11_pedido_por_horizonte')
valid = final_table('11_evaluacion_temporal')

st.title('Pharmacy Intelligence Lab')
st.caption('Examen final | Ciencia de Datos | Mat. Héctor Alexander Román Potosí')
st.markdown('Pronóstico multihorizonte, incertidumbre y optimización de inventarios farmacéuticos.')
with st.sidebar:
    st.header('Protocolo experimental')
    st.write('Histórico: enero 2024 - septiembre 2025')
    st.write('H1: octubre 2025 | H2: noviembre 2025')
    st.metric('Series del pedido', m['series'])
    st.caption('La demanda de la prueba oculta no está disponible.')

tabs = st.tabs(['01 Resumen','02 Auditoría','03 EDA','04 Variables','05 Estadística','06 ML','07 Deep Learning','08 Ensambles','09 Incertidumbre','10 Factor global','11 Productos','12 Pedido final'])

with tabs[0]:
    st.header('Resumen ejecutivo')
    a,b,c,d = st.columns(4)
    a.metric('Registros históricos','33,768')
    b.metric('Servicio temporal', f"{m['servicio_temporal_pct']:.2f}%")
    c.metric('Peor corte', f"{m['peor_corte_pct']:.2f}%")
    d.metric('Inversión final', usd(m['inversion_USD']))
    e,f,g,j = st.columns(4)
    e.metric('Estrategias predictivas', '48')
    f.metric('Variables predictoras', '70')
    g.metric('Mejor WAPE retrospectivo', '24.90%')
    j.metric('Problemas MILP', '700')
    st.info('Modelo elegido: Random Forest directo. La selección prioriza servicio y capital sobre WAPE exclusivamente.')
    st.caption('Política seleccionada por capital mínimo entre las alternativas evaluadas con servicio acumulado ≥ 95% y peor corte ≥ 90%. Calibración nominal: 95,75%. Selección retrospectiva, sin garantía futura.')
    st.dataframe(valid, width="stretch", hide_index=True)
    st.bar_chart(by_h.set_index('objetivo')['inversion_USD'])
    st.caption('Inversión de compra por horizonte (USD); no equivale al capital parado.')
    formula('Política final de reposición', r'Q_i=kF_i', [
        (r'Q_i', 'Cantidad solicitada al proveedor para la combinación sucursal-producto $i$.'),
        (r'F_i', 'Pronóstico central de la demanda del mes correspondiente.'),
        (r'k', 'Factor global de reposición, común a los 1.700 pedidos.'),
        (r'i', 'Índice que identifica una combinación sucursal-producto.')],
        'El pronóstico estima cuánto se venderá. El factor añade protección frente al error de pronóstico; no convierte automáticamente esa cantidad adicional en inventario sobrante.',
        f"Para una demanda pronosticada de 20 unidades, con el factor final del laboratorio, se solicitan $20 \\times {m['factor_final']:.6f} \\approx {20*m['factor_final']:.2f}$ unidades.")

with tabs[1]:
    st.header('Auditoría y calidad del dato')
    formula('Completitud del panel', r'\rho=100\frac{N_{obs}}{N_{teor}}', [
        (r'\rho', 'Porcentaje de observaciones disponibles.'),
        (r'N_{obs}', 'Número de registros mensuales observados: 33.768.'),
        (r'N_{teor}', 'Número de registros posibles para las 1.780 series durante 21 meses: 37.380.')],
        'La completitud permite medir cuánto del panel mensual está realmente registrado. Hay 3.612 meses sin observación. Un registro ausente no equivale a una venta de cero unidades.',
        r'$100\times 33768/37380\approx90.34\%$.')
    evidence(1)

with tabs[2]:
    st.header('Análisis exploratorio')
    formula('Descomposición de la variabilidad', r'\underbrace{\sum_i\sum_{t\in J_i}(y_{it}-\bar y)^2}_{SS_T}=\underbrace{\sum_i n_i(\bar y_i-\bar y)^2}_{SS_B}+\underbrace{\sum_i\sum_{t\in J_i}(y_{it}-\bar y_i)^2}_{SS_W}', [
        (r'y_{it}', 'Venta observada de la serie $i$ durante el mes $t$.'),
        (r'i,t', 'Índices de la serie y del mes, respectivamente.'),
        (r'J_i', 'Conjunto de meses observados de la serie $i$.'),
        (r'n_i', 'Número de meses observados de la serie $i$.'),
        (r'\bar y_i', 'Promedio de ventas de la serie $i$.'),
        (r'\bar y', 'Promedio global de todas las observaciones.'),
        (r'SS_T', 'Suma total de cuadrados: variabilidad total.'),
        (r'SS_B', 'Suma de cuadrados entre series: diferencias entre sus niveles medios.'),
        (r'SS_W', 'Suma de cuadrados dentro de las series: cambios temporales respecto a su propia media.'),
        (r'\sum', 'Suma sobre los índices indicados.')],
        'El 84,52 % de la variabilidad observada corresponde a diferencias entre series y el 15,48 % a cambios dentro de ellas. Por eso importa identificar cada combinación sucursal-producto, además de estudiar su evolución temporal.',
        note='Descomposición retrospectiva; no se incorpora como variable predictiva calculada sobre todo el histórico.')
    formula('Coeficiente de variación', r'CV_i=100\frac{s_i}{\bar y_i}', [
        (r'CV_i', 'Variabilidad relativa de la serie $i$, expresada en porcentaje.'),
        (r's_i', 'Desviación estándar de las ventas de esa serie.'),
        (r'\bar y_i', 'Media de ventas de la serie, que debe ser positiva.'),
        (r'i', 'Índice de la combinación sucursal-producto.')],
        'Mide cuánto fluctúa una serie en relación con su propia demanda media. La mediana observada en las 1.680 series con al menos seis meses es 33,38 %.',
        r'Si la media es 20 unidades y la desviación estándar es 6, entonces $CV=100(6/20)=30\%$.')
    evidence(2)

with tabs[3]:
    st.header('Ingeniería de variables multihorizonte')
    formula('Horizonte de entrega', r'h_i=\left\lceil\frac{L_i}{30}\right\rceil', [
        (r'h_i', 'Número de meses que se proyectan desde el corte para el pedido $i$.'),
        (r'L_i', 'Plazo de entrega del laboratorio en días.'),
        (r'30', 'Conversión convencional de días a meses utilizada en el examen.'),
        (r'\lceil\cdot\rceil', 'Función techo: redondea al entero superior.'),
        (r'i', 'Índice del pedido.')],
        'Los laboratorios con entrega de hasta 30 días corresponden a H1; los que tardan entre 31 y 60 días corresponden a H2. En el pedido final hay 1.418 casos H1 y 282 H2.',
        r'15 días: $\lceil15/30\rceil=1$. 45 días: $\lceil45/30\rceil=2$.')
    formula('Media móvil causal', r'\bar y_{i,t}^{(w)}=\frac{\sum_{j\in J_{i,t,w}} y_{i,t-j}}{|J_{i,t,w}|}', [
        (r'\bar y_{i,t}^{(w)}', 'Media de las ventas observadas dentro de los últimos $w$ meses hasta el corte $t$.'),
        (r'i', 'Índice de la serie sucursal-producto.'),
        (r't', 'Mes de corte; último mes que puede utilizarse.'),
        (r'w', 'Tamaño de la ventana mensual (por ejemplo, 3, 6 o 12 meses).'),
        (r'j', 'Rezago mensual; $j=0$ corresponde al propio corte.'),
        (r'J_{i,t,w}', 'Rezagos observados de la ventana, entre 0 y $w-1$.'),
        (r'y_{i,t-j}', 'Venta registrada hace $j$ meses.'),
        (r'|J_{i,t,w}|', 'Número de observaciones disponibles dentro de la ventana.'),
        (r'\sum', 'Suma de los valores observados.')],
        'Resume el nivel reciente de demanda sin utilizar información futura. Los meses sin observación se excluyen de la suma y del denominador; si no hay observaciones, la variable queda ausente.',
        r'Para una ventana de tres meses con ventas 10, sin registro y 20, la media es $(10+20)/2=15$, no 10.')
    formula('Codificación cíclica del mes', r'x_{sin}=\sin(2\pi m/12),\quad x_{cos}=\cos(2\pi m/12)', [
        (r'm', 'Mes objetivo del calendario (enero = 1, diciembre = 12).'),
        (r'x_{sin},x_{cos}', 'Dos componentes de la codificación temporal del mes.'),
        (r'\pi', 'Constante matemática pi.'),
        (r'12', 'Número de meses del ciclo anual.'),
        (r'\sin,\cos', 'Funciones trigonométricas que representan la posición en el ciclo.')],
        'La representación circular permite que diciembre y enero sean meses cercanos matemáticamente, en lugar de tratarlos como extremos alejados.',
        note='Representación matemática habitual de las variables mes_objetivo_sin y mes_objetivo_cos.')
    st.markdown('**Validación temporal:** para entrenar en un corte, solo se utilizan filas cuya etiqueta objetivo ya se conoce en esa fecha. Las seis pruebas de invariancia temporal de la fase 3 fueron satisfactorias.')
    evidence(3)

with tabs[4]:
    st.header('Laboratorio estadístico')
    formula('Error absoluto ponderado (WAPE)', r'WAPE=100\frac{\sum_{i=1}^{N}|D_i-F_i|}{\sum_{i=1}^{N}D_i}', [
        (r'WAPE', 'Error absoluto total como porcentaje de la demanda total.'),
        (r'D_i', 'Demanda real observada del caso $i$.'),
        (r'F_i', 'Demanda pronosticada del caso $i$.'),
        (r'i,N', 'Índice y número total de casos evaluados.'),
        (r'|D_i-F_i|', 'Magnitud del error, sin distinguir exceso de defecto.'),
        (r'\sum', 'Suma sobre todos los casos evaluados.')],
        'Cuanto menor es el WAPE, menor es el error absoluto acumulado en relación con el volumen real. No es una tasa de aciertos ni el nivel de servicio.',
        r'Si la demanda total es 100 y la suma de los errores absolutos es 25, el WAPE es $25\%$.')
    formula('MAE y RMSE', r'MAE=\frac{1}{N}\sum_i|F_i-D_i|,\quad RMSE=\sqrt{\frac{1}{N}\sum_i(F_i-D_i)^2}', [
        (r'MAE', 'Error absoluto medio, en unidades de demanda.'),
        (r'RMSE', 'Raíz del error cuadrático medio, en unidades de demanda.'),
        (r'F_i,D_i', 'Pronóstico y demanda real del caso $i$.'),
        (r'N,i', 'Número total de casos e índice de cada caso.'),
        (r'\sum', 'Suma de los errores sobre los casos evaluados.')],
        'El MAE expresa el error típico en unidades. El RMSE penaliza con mayor intensidad los errores grandes. Ambos se minimizan.')
    formula('Sesgo porcentual', r'B=100\frac{\sum_i(F_i-D_i)}{\sum_i D_i}', [
        (r'B', 'Sesgo agregado porcentual.'),
        (r'F_i,D_i', 'Pronóstico y demanda real del caso $i$.'),
        (r'i,\sum', 'Índice del caso y suma sobre todas las observaciones.')],
        'Un sesgo negativo indica subestimación neta; uno positivo indica sobreestimación neta. Un sesgo cercano a cero no significa que todos los errores individuales sean pequeños.',
        r'Si el total pronosticado es 95 y la demanda total es 100, el sesgo es $-5\%$.')
    formula('Media exponencial ponderada', r'F_{i,t+h}=\frac{\sum_{j\in J}w_jy_{i,t-j}}{\sum_{j\in J}w_j},\qquad w_j=\lambda^j', [
        (r'F_{i,t+h}', 'Pronóstico de la serie $i$ para el horizonte $h$ desde el corte $t$.'),
        (r'i,t,h', 'Índices de serie, corte temporal y horizonte mensual.'),
        (r'J', 'Conjunto de rezagos observados considerados.'),
        (r'j', 'Antigüedad de una observación en meses.'),
        (r'y_{i,t-j}', 'Venta histórica observada hace $j$ meses.'),
        (r'w_j', 'Peso asignado a la observación de rezago $j$.'),
        (r'\lambda', 'Factor de decaimiento entre 0 y 1; controla cuánto disminuye el peso con la antigüedad.'),
        (r'\sum', 'Suma sobre los rezagos incluidos.')],
        'Da mayor importancia a las ventas recientes, pero conserva información de los meses anteriores. La división entre la suma de pesos normaliza la media.',
        r'Con ventas reciente y anterior de 20 y 10, y pesos 1 y 0,5, se obtiene $(20+0.5\times10)/1.5=16.67$.',
        'Formulación conceptual; los parámetros efectivos se consultan en los resultados del laboratorio estadístico.')
    evidence(4)

with tabs[5]:
    st.header('Machine Learning')
    formula('Random Forest', r'F(x)=\frac{1}{B}\sum_{b=1}^{B}T_b(x)', [
        (r'F(x)', 'Pronóstico final del bosque para los predictores $x$.'),
        (r'x', 'Vector de variables disponibles al corte: rezagos, medias, metadatos, entre otras.'),
        (r'B', 'Número de árboles del bosque.'),
        (r'b', 'Índice de un árbol individual.'),
        (r'T_b(x)', 'Pronóstico que produce el árbol $b$ para la entrada $x$.'),
        (r'\sum', 'Suma de los pronósticos de los árboles.')],
        'Cada árbol aprende relaciones entre los predictores y la demanda. El promedio reduce la dependencia de un solo árbol. Random Forest directo fue elegido para el pedido final por el compromiso entre servicio, capital y estabilidad temporal, no por tener el menor WAPE.',
        r'Si tres árboles predicen 18, 21 y 24 unidades, el bosque predice $(18+21+24)/3=21$.')
    formula('Correcciones de una referencia', r'F_{add}=F_0+g(x),\qquad F_{mult}=F_0r(x)', [
        (r'F_0', 'Pronóstico de referencia obtenido a partir del historial.'),
        (r'x', 'Variables predictoras conocidas al corte.'),
        (r'g(x)', 'Corrección aditiva aprendida, en unidades de demanda.'),
        (r'r(x)', 'Factor multiplicativo aprendido, sin unidades.'),
        (r'F_{add}', 'Pronóstico después de sumar la corrección.'),
        (r'F_{mult}', 'Pronóstico después de multiplicar por la corrección.')],
        'En vez de aprender toda la demanda desde cero, el modelo puede aprender cuánto corregir una referencia estadística. La corrección aditiva cambia el nivel en unidades; la multiplicativa lo cambia proporcionalmente.',
        r'Para $F_0=20$, una corrección de $+4$ unidades o un factor de $1.2$ producen un pronóstico de 24.',
        'Representación conceptual de las variantes; no especifica la transformación interna ni los hiperparámetros de cada modelo.')
    evidence(5)

with tabs[6]:
    st.header('Deep Learning')
    formula('Transformación neuronal', r'z^{(l)}=\phi_l(W_lz^{(l-1)}+b_l)', [
        (r'l', 'Índice de la capa de la red neuronal.'),
        (r'z^{(l-1)}', 'Vector de entrada procedente de la capa anterior.'),
        (r'W_l', 'Matriz de pesos entrenables; combina las entradas.'),
        (r'b_l', 'Vector de sesgos entrenables; desplaza el resultado de la transformación.'),
        (r'\phi_l', 'Función de activación, que permite incorporar relaciones no lineales.'),
        (r'z^{(l)}', 'Vector de salida de la capa.')],
        'Una capa combina sus entradas mediante pesos y sesgos y transforma el resultado. Durante el entrenamiento se ajustan esos parámetros para reducir la función de pérdida.',
        r'Una neurona con entradas 2 y 3, pesos 0,5 y 1, y sesgo 1 obtiene $0.5(2)+1(3)+1=5$ antes de aplicar la activación.',
        'Ecuación genérica de una capa densa; no describe por sí sola todas las arquitecturas recurrentes (GRU y LSTM) o convolucionales temporales (TCN) evaluadas.')
    st.markdown('El MLP combina variables mediante capas densas; GRU y LSTM incorporan memoria mediante compuertas recurrentes; la TCN utiliza convoluciones sobre secuencias temporales. Las arquitecturas se comparan mediante los mismos casos de validación temporal. Una mayor complejidad no implica necesariamente un menor error fuera de muestra.')
    evidence(6)

with tabs[7]:
    st.header('Ensambles matemáticos')
    formula('Combinación convexa', r'F_i=\sum_{m=1}^{M}w_mF_{im},\qquad w_m\geq0,\qquad\sum_{m=1}^{M}w_m=1', [
        (r'F_i', 'Pronóstico combinado para el caso $i$.'),
        (r'i', 'Índice del caso evaluado.'),
        (r'M', 'Número de modelos que participan en el ensamble.'),
        (r'm', 'Índice del modelo base.'),
        (r'F_{im}', 'Pronóstico del modelo $m$ para el caso $i$.'),
        (r'w_m', 'Peso no negativo que determina la contribución del modelo $m$.'),
        (r'\sum', 'Suma sobre los modelos participantes.')],
        'El ensamble combina modelos con distintos patrones de error. Los pesos no negativos suman uno, de modo que el resultado es un promedio ponderado. Una combinación puede ser más estable que un modelo individual, pero debe validarse temporalmente.',
        r'Con pronósticos 20 y 30 y pesos 0,7 y 0,3: $F=0.7(20)+0.3(30)=23$.')
    formula('Optimización de pesos por error absoluto', r'\min_{\boldsymbol w}\sum_i\left|D_i-\sum_m w_m F_{im}\right|', [
        (r'\boldsymbol w', 'Vector de pesos que se busca optimizar, sujeto a las restricciones convexas anteriores.'),
        (r'D_i', 'Demanda real del caso $i$ en los datos de calibración.'),
        (r'F_{im}', 'Pronóstico del modelo base $m$ para el caso $i$.'),
        (r'i,m', 'Índices de caso y modelo, respectivamente.'),
        (r'|\cdot|', 'Valor absoluto del error de la combinación.'),
        (r'\min,\sum', 'Minimización del objetivo y sumas de casos y modelos.')],
        'Al mantener fijo el total de demanda real, minimizar la suma de errores absolutos equivale a minimizar el WAPE de esa muestra. El problema se puede expresar mediante programación lineal usando variables auxiliares.',
        note='Objetivo básico sin penalización adicional; las variantes regularizadas pueden incorporar otros términos.')
    evidence(7)

with tabs[8]:
    st.header('Incertidumbre y riesgo')
    formula('Intervalo predictivo empírico', r'[L_i,U_i]=[F_iq_{\alpha/2}(R),F_iq_{1-\alpha/2}(R)],\quad R=D/F', [
        (r'L_i,U_i', 'Límite inferior y superior del intervalo para el caso $i$.'),
        (r'F_i', 'Pronóstico central positivo del caso $i$.'),
        (r'R', 'Conjunto de cocientes históricos demanda real / pronóstico positivo, disponibles al corte.'),
        (r'D,F', 'Demanda observada y pronóstico de cada caso histórico de calibración.'),
        (r'q_p(R)', 'Cuantil empírico de nivel $p$ de los cocientes históricos.'),
        (r'\alpha', 'Fracción nominal que queda fuera del intervalo bilateral.'),
        (r'i,p', 'Índice del caso y nivel del cuantil, respectivamente.')],
        'El intervalo estima un rango de demanda utilizando la magnitud de errores históricos relativos. Para cobertura nominal del 90 % se utilizan los cuantiles 5 % y 95 %. La cobertura observada puede ser menor.',
        r'Con $F_i=20$ y cuantiles ilustrativos 0,6 y 1,5, el intervalo es $[12,30]$ unidades.')
    formula('Cobertura empírica', r'\widehat{P}=\frac{100}{N}\sum_{i=1}^{N}\mathbf{1}_{\{L_i\leq D_i\leq U_i\}}', [
        (r'\widehat{P}', 'Porcentaje de demandas reales contenidas en los intervalos.'),
        (r'N,i', 'Número de casos evaluados e índice de cada caso.'),
        (r'D_i', 'Demanda real observada.'),
        (r'L_i,U_i', 'Límites inferior y superior.'),
        (r'\mathbf{1}', 'Indicador: vale 1 si la demanda está dentro del intervalo y 0 si está fuera.'),
        (r'\sum', 'Suma de los indicadores de cobertura.')],
        'Compara la cobertura alcanzada en validación con la cobertura nominal. No debe confundirse con el servicio de inventario, que solo exige cubrir la demanda desde arriba.',
        'Si 88 de 100 demandas están dentro de sus intervalos, la cobertura empírica es 88 %.')
    formula('Bootstrap pareado', r'\Delta=WAPE_A-WAPE_B', [
        (r'A,B', 'Dos modelos evaluados sobre los mismos casos.'),
        (r'WAPE_A,WAPE_B', 'Errores WAPE de ambos modelos, expresados en porcentaje.'),
        (r'\Delta', 'Mejora de B respecto de A, en puntos porcentuales.')],
        'Se remuestrean los bloques mensuales manteniendo emparejados los errores de ambos modelos. Una diferencia positiva favorece a B. Si el intervalo bootstrap incluye el cero, no hay evidencia concluyente de superioridad mediante ese procedimiento.',
        r'Si A tiene WAPE de 26 % y B de 25 %, entonces $\Delta=1$ punto porcentual.',
        'El reducido número de bloques temporales limita la fuerza de la inferencia; no es una garantía futura.')
    evidence(8)

with tabs[9]:
    st.header('Optimización global')
    formula('Nivel de servicio del inventario', r'S(k)=\frac{100}{N}\sum_{i=1}^{N}\mathbf{1}_{\{kF_i\geq D_i\}}', [
        (r'S(k)', 'Porcentaje de pedidos que cubren completamente su demanda.'),
        (r'k', 'Factor global de reposición.'),
        (r'N', 'Número total de casos evaluados.'),
        (r'i', 'Índice del caso.'),
        (r'F_i', 'Demanda pronosticada.'),
        (r'D_i', 'Demanda real observada.'),
        (r'kF_i', 'Cantidad solicitada al proveedor.'),
        (r'\mathbf{1}', 'Función indicadora: 1 cuando el pedido cubre la demanda y 0 cuando existe faltante.'),
        (r'\sum', 'Suma de los indicadores de todos los casos.')],
        'Un pedido se cuenta como cubierto solamente si todas las unidades demandadas están disponibles en la cantidad solicitada. No se mide la proporción de unidades atendidas.',
        r'Si se cubren 95 de 100 pedidos, $S(k)=95\%$.')
    formula('Tasa de unidades atendidas (fill rate)', r'FR(k)=100\frac{\sum_i\min(kF_i,D_i)}{\sum_iD_i}', [
        (r'FR(k)', 'Porcentaje de unidades de demanda atendidas.'),
        (r'k,F_i,D_i', 'Factor de reposición, pronóstico y demanda real del caso $i$.'),
        (r'i,\sum', 'Índice del pedido y suma sobre los casos evaluados.'),
        (r'\min(kF_i,D_i)', 'Unidades atendidas; no pueden superar ni el pedido ni la demanda.')],
        'Un pedido parcialmente atendido aporta al fill rate aunque no se cuente como cubierto en el nivel de servicio.',
        'Si dos pedidos demandan 10 unidades cada uno y se entregan 9 y 10, el servicio es 50 % y el fill rate es 95 %.')
    formula('Capital parado', r'C(k)=\sum_i c_i\max(kF_i-D_i,0)', [
        (r'C(k)', 'Valor monetario acumulado del excedente en los casos evaluados, en USD.'),
        (r'i', 'Índice del pedido.'),
        (r'c_i', 'Costo unitario del producto correspondiente al pedido.'),
        (r'k,F_i,D_i', 'Factor de reposición, demanda pronosticada y demanda real.'),
        (r'\max(kF_i-D_i,0)', 'Unidades sobrantes; vale cero si no hay excedente.'),
        (r'\sum', 'Suma del valor de los excedentes de todos los casos.')],
        'Mide el valor de las unidades no consumidas dentro de cada caso de evaluación. No representa el presupuesto total de compra ni un saldo físico de inventario acumulado a través de meses.',
        r'Si se piden 30 unidades, se venden 24 y cada unidad cuesta 5 USD, el capital parado es $(30-24)5=30$ USD.')
    formula('Factor continuo mínimo', r'k_\alpha=r_{(\lceil N\alpha\rceil)},\qquad r_i=D_i/F_i', [
        (r'k_\alpha', 'Menor factor continuo que alcanza el objetivo de servicio en la muestra.'),
        (r'\alpha', 'Servicio requerido como fracción entre 0 y 1.'),
        (r'N', 'Número total de casos.'),
        (r'D_i,F_i', 'Demanda observada y pronóstico positivo del caso $i$.'),
        (r'r_i', 'Factor mínimo necesario para cubrir ese caso.'),
        (r'r_{(j)}', 'Cociente ubicado en la posición $j$ después de ordenar de menor a mayor.'),
        (r'\lceil N\alpha\rceil', 'Número entero mínimo de pedidos que deben cubrirse.')],
        'Al aumentar el factor, el servicio y el capital parado no disminuyen. Por ello, el menor factor que cumple la restricción también minimiza el capital en esa muestra para el pronóstico fijado.',
        r'Con cocientes 1, 1,2, 1,5 y 2, un servicio del 75 % exige cubrir tres de cuatro casos; el factor mínimo es 1,5.',
        'Óptimo retrospectivo con pronósticos positivos; no equivale a una garantía de servicio futuro.')
    evidence(9)

with tabs[10]:
    st.header('Optimización diferenciada')
    formula('Programación lineal entera por producto', r'\min_{\boldsymbol x}\sum_{p=1}^{P}\sum_{j=1}^{J_p}C_{pj}x_{pj}', [
        (r'P', 'Número de productos: 17.'),
        (r'p', 'Índice del producto.'),
        (r'J_p', 'Número de opciones de factor candidatas para el producto $p$.'),
        (r'j', 'Índice de una opción de factor de reposición.'),
        (r'C_{pj}', 'Capital parado de la opción $j$ para el producto $p$, calculado en los datos de calibración.'),
        (r'x_{pj}', 'Variable binaria: 1 si se elige la opción y 0 en otro caso.'),
        (r'\boldsymbol x', 'Conjunto de todas las decisiones binarias.'),
        (r'\min,\sum', 'Minimización y suma del capital de las opciones seleccionadas.')],
        'El optimizador selecciona un factor para cada producto buscando reducir el excedente monetario, sin dejar de cumplir las restricciones de servicio especificadas.')
    formula('Restricciones de selección y cobertura', r'\sum_{j=1}^{J_p}x_{pj}=1\quad\forall p,\qquad\sum_{p=1}^{P}\sum_{j=1}^{J_p} A_{pj}x_{pj}\geq\lceil N\alpha\rceil,\qquad x_{pj}\in\{0,1\}', [
        (r'x_{pj}', 'Decisión binaria para el producto $p$ y la opción $j$.'),
        (r'p,j,P,J_p', 'Producto, opción, número de productos y número de opciones disponibles.'),
        (r'A_{pj}', 'Cantidad de casos completamente cubiertos por esa opción en la calibración.'),
        (r'N', 'Cantidad total de casos de calibración.'),
        (r'\alpha', 'Fracción mínima de servicio exigida.'),
        (r'\lceil N\alpha\rceil', 'Número entero mínimo de casos que deben cubrirse.'),
        (r'\forall p', 'La primera condición se aplica a cada producto.'),
        (r'\sum', 'Suma sobre los productos y las opciones correspondientes.')],
        'La primera condición obliga a elegir exactamente un factor por producto. La segunda garantiza el mínimo de casos cubiertos en la calibración. Las restricciones por producto o categoría añaden mínimos específicos para esos grupos.',
        'Para 100 casos y un objetivo del 90 %, las opciones seleccionadas deben cubrir al menos 90 casos.',
        'La optimalidad se refiere al conjunto finito de factores candidatos y a la tolerancia del optimizador.')
    st.dataframe(final_table('11_parte4_comparacion'), width="stretch", hide_index=True)
    st.dataframe(final_table('11_parte4_factores'), width="stretch", hide_index=True)
    st.markdown('**Resultado experimental:** la optimización diferenciada redujo el capital retrospectivo, pero esa ventaja no se mantuvo bajo las restricciones de servicio comparadas en validación temporal. La entrega conserva un factor global.')
    evidence(10)

with tabs[11]:
    st.header('Pedido definitivo')
    a,b,c = st.columns(3)
    a.metric('Factor global',f"{m['factor_final']:.6f}")
    b.metric('Unidades',f"{m['unidades_pedidas']:,.2f}")
    c.metric('Inversión',usd(m['inversion_USD']))
    formula('Inversión total de compra', r'I=\sum_{i=1}^{N} c_iQ_i', [
        (r'I', 'Presupuesto total estimado de compra, en USD.'),
        (r'c_i', 'Costo unitario del producto del pedido $i$.'),
        (r'Q_i', 'Cantidad solicitada para el pedido $i$, calculada como $kF_i$.'),
        (r'N,i', 'Número total de pedidos (1.700) e índice de cada pedido.'),
        (r'\sum', 'Suma del costo de todos los pedidos.')],
        'La inversión de compra incluye todas las unidades solicitadas. El capital parado final solo se podrá calcular cuando se conozca la demanda real.',
        'Para 30 unidades de un producto cuyo costo unitario es 5 USD, la inversión de ese pedido es 150 USD.')
    formula('Sensibilidad ante cambios de demanda', r'D_i^{(\delta)}=(1+\delta)D_i,\qquad S(\delta)=\frac{100}{N}\sum_i\mathbf{1}_{\{Q_i\geq D_i^{(\delta)}\}}', [
        (r'D_i', 'Demanda real histórica del caso $i$.'),
        (r'\delta', 'Cambio relativo hipotético de demanda; 0,10 equivale a un aumento del 10 %.'),
        (r'D_i^{(\delta)}', 'Demanda histórica modificada por el escenario.'),
        (r'Q_i', 'Cantidad histórica solicitada, que permanece fija durante el experimento.'),
        (r'N,i', 'Número de casos históricos evaluados (6.580) e índice de cada caso.'),
        (r'S(\delta)', 'Servicio acumulado bajo el escenario de demanda.'),
        (r'\mathbf{1},\sum', 'Indicador de cobertura completa y suma de los casos.')],
        'La prueba de estrés permite observar cuánto se deteriora el nivel de servicio si la demanda aumenta, sin modificar la política de compra ya evaluada.',
        r'Una demanda histórica de 20 unidades con un incremento del 10 % se convierte en $20(1+0.10)=22$ unidades.',
        'Escenarios hipotéticos sobre validación histórica; no son predicciones de la prueba oculta.')
    st.subheader('Simulador de estrés histórico')
    shock = st.slider('Cambio uniforme de demanda (%)', -20.0, 30.0, 0.0, 0.5)
    D = history.D.to_numpy()*(1+shock/100)
    Q = history.Q.to_numpy()
    ok = Q >= D
    worst = pd.DataFrame({'corte':history.corte,'ok':ok}).groupby('corte').ok.mean().min()*100
    a,b,c = st.columns(3)
    a.metric('Servicio acumulado',f'{100*ok.mean():.2f}%')
    b.metric('Peor corte',f'{worst:.2f}%')
    c.metric('Capital parado',usd(np.sum(np.maximum(Q-D,0)*history.costo_unitario.to_numpy())))
    st.caption('Escenario hipotético aplicado a los 6.580 casos históricos, no a la demanda oculta.')
    st.subheader('Explorador de pedidos')
    filtered = detail.copy()
    a,b,c = st.columns(3)
    for col, name in zip([a,b,c],['producto','sucursal','laboratorio']):
        choices = col.multiselect(name.capitalize(), sorted(detail[name].unique()), key=f'filter_{name}')
        if choices:
            filtered = filtered.loc[filtered[name].isin(choices)]
    st.write(f'{len(filtered):,} series | Inversión filtrada: {usd(filtered.inversion_USD.sum())}')
    st.dataframe(filtered[['sucursal','producto','laboratorio','objetivo','F','k','unidades_a_pedir','inversion_USD']], width="stretch", hide_index=True)
    if ORDER.exists():
        raw = ORDER.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest == m['sha256']:
            st.success('CSV oficial íntegro: SHA-256 coincide con el manifiesto.')
            st.download_button('Descargar pedidos.csv', raw, 'pedidos.csv', 'text/csv')
        else:
            st.error('El CSV no coincide con el manifiesto. Descarga bloqueada.')
    else:
        st.error('No se encontró entrega/pedidos.csv.')
    evidence(11)
