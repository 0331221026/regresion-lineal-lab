from pathlib import Path
import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
st.set_page_config(page_title='Regresión lineal: potencia y publicidad',layout='wide')
BASE=Path(__file__).resolve().parent
OUT=BASE/'resultados'
if not (OUT/'metricas.json').exists():
    st.error('Faltan los resultados del entrenamiento. Sube la carpeta resultados/ completa o ejecuta python modelo.py.'); st.stop()
r=json.loads((OUT/'metricas.json').read_text(encoding='utf-8'))
@st.cache_resource
def cargar_modelo(ruta):
    return joblib.load(ruta)  # cargar solo modelos propios de este repositorio
st.title("Regresión lineal: potencia y publicidad")
st.caption('Módulo III · Metodología CRISP-DM · Prototipo académico')
st.markdown('Selecciona un ejercicio, revisa sus métricas y prueba una nueva predicción. Los modelos ya están entrenados.')
caso=st.radio('Ejercicio',['potencia','publicidad'],horizontal=True,format_func=lambda v: {'potencia':'Potencia eléctrica','publicidad':'Inversión publicitaria'}[v])
a=r[caso]; st.subheader('Resultados del modelo')
filas=[]
for nombre, res in a['modelos'].items():
    for fase,met in res.items():
        if fase in ['train','val','test']: filas.append({'Modelo':nombre,'Conjunto':{'train':'Entrenamiento','val':'Validación','test':'Prueba'}[fase],**met})
if caso=='potencia': filas.extend([{'Modelo':'Final','Conjunto':{'dev':'Desarrollo (80 %)','test':'Prueba (20 %)'}[f],**a[f]} for f in ['dev','test']])
st.dataframe(pd.DataFrame(filas).rename(columns={'R2':'R²'}),hide_index=True)
st.caption('Entrenamiento: datos utilizados para aprender. Validación: datos para elegir el modelo. Prueba: datos reservados para medir el rendimiento en casos nuevos. En potencia, desarrollo reúne entrenamiento y validación para ajustar el modelo final.')
st.image(str(OUT/f'{caso}_correlacion.png')); st.image(str(OUT/f'{caso}_diagnostico.png'))
st.subheader('Interpretación de los errores de predicción')
unidad='MW' if caso=='potencia' else 'miles de unidades'
objetivo='potencia eléctrica neta' if caso=='potencia' else 'ventas'
st.write(f'Un error o residuo es la diferencia entre la {objetivo} real y la estimada. Un residuo positivo indica que se estimó menos de lo que ocurrió; uno negativo indica que se estimó de más.')
st.latex(r'e_i=y_i-\hat{y}_i')
st.caption('yᵢ = valor real; ŷᵢ = valor estimado; n = cantidad de observaciones; ȳ = promedio de los valores reales.')
for nombre,formula,exp in [
 ('MAE — Error absoluto medio',r'MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|',f'Promedia la magnitud de los errores sin que los signos se cancelen. Se expresa en {unidad}.'),
 ('MSE — Error cuadrático medio',r'MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2',f'Eleva cada error al cuadrado antes de promediar; los errores grandes pesan más. Se expresa en ({unidad})².'),
 ('RMSE — Raíz del error cuadrático medio',r'RMSE=\sqrt{MSE}',f'Regresa a {unidad}. Sirve para valorar errores grandes en la escala original.'),
 ('R² — Coeficiente de determinación',r'R^2=1-\frac{\sum_i(y_i-\hat{y}_i)^2}{\sum_i(y_i-\bar{y})^2}','Mide qué parte de la variación real explica el modelo frente a usar el promedio. No es un porcentaje de aciertos ni una garantía de exactitud.')]:
    st.markdown('**'+nombre+'**'); st.latex(formula); st.write(exp)
def escala_error(v):
    return f'{v:.3f} MW' if caso=='potencia' else f'{v*1000:,.0f} unidades vendidas'
def calidad(nombre,ent,pr):
    st.markdown(f'### {nombre}: interpretación en datos de prueba')
    st.write(f"**MAE = {pr['MAE']:.4f}.** La diferencia absoluta media entre {objetivo} real y estimada fue de {escala_error(pr['MAE'])}.")
    st.write(f"**MSE = {pr['MSE']:.4f} ({unidad})².** Es el promedio de los errores cuadrados; no se interpreta como una cantidad directa de {objetivo}.")
    st.write(f"**RMSE = {pr['RMSE']:.4f} {unidad}** (√{pr['MSE']:.4f}): la magnitud del error sensible a desviaciones grandes equivale a {escala_error(pr['RMSE'])}.")
    st.write(f"**R² = {pr['R2']:.2%}.** El modelo explica ese porcentaje de la variación observada de {objetivo}; el {1-pr['R2']:.2%} restante no queda explicado por el ajuste.")
    st.write(f"**Generalización:** R² de ajuste {ent['R2']:.2%} y de prueba {pr['R2']:.2%} (cambio {(pr['R2']-ent['R2'])*100:+.2f} puntos porcentuales). RMSE de ajuste {escala_error(ent['RMSE'])} y de prueba {escala_error(pr['RMSE'])} (cambio {(pr['RMSE']/ent['RMSE']-1)*100:+.2f} %). No se observa una caída fuerte de R² en esta partición, aunque eso no descarta sobreajuste en otros datos. No hay una tolerancia universal: se compara el error con las necesidades operativas.")
comparar=[('Modelo final de potencia',a['dev'],a['test'])] if caso=='potencia' else [('Ventas con televisión únicamente',a['modelos']['Simple TV']['train'],a['modelos']['Simple TV']['test']),('Ventas con los tres canales',a['modelos']['Múltiple']['train'],a['modelos']['Múltiple']['test'])]
for nombre,ent,pr in comparar: calidad(nombre,ent,pr)
if caso=='potencia':
    st.info('Uso recomendado: planificación de generación eléctrica en condiciones similares a las observadas. El error medio de unos 3,62 MW debe compararse con la tolerancia de operación de la central; no sustituye mediciones reales ni controles de seguridad.')
else:
    st.info('Uso recomendado: el modelo simple sirve como referencia cuando solo se conoce el gasto en TV. El múltiple es más útil para planificar campañas con los tres presupuestos porque presenta menores errores de prueba. Ninguno demuestra causalidad ni garantiza ventas o rentabilidad.')
if caso=='publicidad':
    simple=a['modelos']['Simple TV']; multiple=a['modelos']['Múltiple']
    st.write(f"Con las mismas 40 observaciones de prueba, el modelo múltiple reduce el RMSE en {(1-multiple['test']['RMSE']/simple['test']['RMSE'])*100:.2f}% respecto al simple. Por ello, es preferible para estimar ventas cuando se conocen los tres presupuestos.")
    st.image(str(OUT/'publicidad_recta.png'),caption='Recta simple: TV frente a ventas')
    # Comparación de residuos del mismo conjunto de prueba, sin volver a ajustar el modelo.
    from sklearn.model_selection import train_test_split
    d=pd.read_csv(BASE/'Advertising.csv'); _,te=train_test_split(d,test_size=.2,random_state=42)
    p0=simple['intercepto']+simple['coef']['TV']*te.TV
    p1=cargar_modelo(OUT/'publicidad.joblib').predict(te[['TV','radio','newspaper']])
    st.write(f'Ejemplo real de prueba: se vendieron {te.sales.iloc[0]*1000:,.0f} unidades; el modelo simple estimó {p0.iloc[0]*1000:,.0f} y el múltiple {p1[0]*1000:,.0f}. Sus errores real menos estimado fueron {(te.sales.iloc[0]-p0.iloc[0])*1000:+,.0f} y {(te.sales.iloc[0]-p1[0])*1000:+,.0f} unidades, respectivamente.')
    st.dataframe(pd.DataFrame({'Ventas reales':te.sales,'Predicción simple':p0,'Error simple':te.sales-p0,'Predicción múltiple':p1,'Error múltiple':te.sales-p1}).head(8).round(3),hide_index=True)
else:
    st.image(str(OUT/'potencia_recta_residuos.png'))
    preds=pd.read_csv(OUT/'potencia_predicciones.csv'); e=preds.iloc[0]
    st.write(f'Ejemplo de prueba: la central produjo {e.real:.3f} MW; se estimaron {e.predicho:.3f} MW. Residuo = {e.real:.3f} − {e.predicho:.3f} = {e.residuo:.3f} MW.')
    st.dataframe(preds.head(8).rename(columns={'real':'Potencia real (MW)','predicho':'Potencia estimada (MW)','residuo':'Error (MW)'}).round(3),hide_index=True)
st.subheader('Simulación de una nueva observación')
base={'AT':15.,'V':40.,'AP':1015.,'RH':75.} if caso=='potencia' else {'TV':180.,'radio':35.,'newspaper':15.}
labels={'AT':'Temperatura del aire (°C)','V':'Vacío de escape (cm Hg)','AP':'Presión atmosférica (mbar)','RH':'Humedad relativa (%)','TV':'Televisión (miles USD)','radio':'Radio (miles USD)','newspaper':'Periódico (miles USD)'}
def entradas(claves,prefijo):
    return {k:st.number_input(labels[k],min_value=float(a['rangos'][k]['min']),max_value=float(a['rangos'][k]['max']),value=float(base[k]),key=prefijo+k) for k in claves}
def mostrar_ecuacion(b0,coef,val):
    st.code('ŷ = '+f'{b0:.6f}'+''.join(f' {b:+.6f} × {k}' for k,b in coef.items()),language=None)
    st.write('Sustitución: '+f'{b0:.6f}'+''.join(f' {b:+.6f} × {val[k]:.3f}' for k,b in coef.items()))
    st.dataframe(pd.DataFrame([{'Término':'Intercepto','Valor':b0}]+[{'Término':k,'Valor':b*val[k]} for k,b in coef.items()]).round(4),hide_index=True)
if caso=='potencia':
    val=entradas(['AT','V','AP','RH'],'pot_'); m=cargar_modelo(OUT/'potencia.joblib')
    pred=float(m.predict(pd.DataFrame([val]))[0]); mostrar_ecuacion(a['intercepto'],a['coef'],val)
    st.metric('Potencia neta estimada',f'{pred:.3f} MW')
    st.success(f'Para estas condiciones de operación, se estima que la central generará {pred:.3f} MW de potencia eléctrica neta.')
    st.write(f"En la prueba, el error absoluto medio fue {a['test']['MAE']:.3f} MW y el RMSE fue {a['test']['RMSE']:.3f} MW. Son errores históricos, no un intervalo de predicción para esta lectura.")
else:
    t1,t2=st.tabs(['Regresión lineal simple (solo TV)','Regresión lineal múltiple (TV, radio y periódico)'])
    with t1:
        st.markdown('Este modelo utiliza exclusivamente el gasto en TV. Por cada mil dólares adicionales, estima aproximadamente 46.53 unidades adicionales vendidas. No considera radio ni periódico.')
        val=entradas(['TV'],'simple_'); b0=simple['intercepto']; coef=simple['coef']; pred=b0+coef['TV']*val['TV']
        mostrar_ecuacion(b0,coef,val); st.metric('Ventas estimadas · modelo simple',f'{pred:.3f} miles de unidades'); st.success(f'Con una inversión de USD {val["TV"]*1000:,.0f} en televisión, la empresa podría vender aproximadamente {pred*1000:,.0f} unidades según el modelo simple.')
        st.write(f"Confiabilidad: en las campañas de prueba, el error absoluto medio fue de {escala_error(simple['test']['MAE'])} y el R² de {simple['test']['R2']:.2%}. No se conocen los errores de esta campaña futura.")
    with t2:
        st.markdown('Este modelo incorpora tres canales. Cada coeficiente representa el cambio estimado al aumentar ese presupuesto en mil dólares, manteniendo los demás constantes. No demuestra causalidad ni rentabilidad.')
        val=entradas(['TV','radio','newspaper'],'multi_'); m=cargar_modelo(OUT/'publicidad.joblib'); pred=float(m.predict(pd.DataFrame([val]))[0]); mostrar_ecuacion(multiple['intercepto'],multiple['coef'],val)
        st.metric('Ventas estimadas · modelo múltiple',f'{pred:.3f} miles de unidades'); st.success(f'Con USD {val["TV"]*1000:,.0f} en TV, USD {val["radio"]*1000:,.0f} en radio y USD {val["newspaper"]*1000:,.0f} en periódico, se estiman {pred*1000:,.0f} unidades vendidas.')
        st.write(f"Confiabilidad: en las campañas de prueba, el error absoluto medio fue de {escala_error(multiple['test']['MAE'])} y el R² de {multiple['test']['R2']:.2%}. Es la mejor alternativa de las dos cuando se conocen los tres presupuestos.")
    with st.expander('Recta simple y ajuste manual didáctico'):
        d=pd.read_csv(BASE/'Advertising.csv'); b0=st.slider('Intercepto manual',0.,20.,float(simple['intercepto'])); b1=st.slider('Pendiente manual',-.10,.15,float(simple['coef']['TV']),.001)
        fig,ax=plt.subplots(); ax.scatter(d.TV,d.sales,alpha=.5); x=np.linspace(d.TV.min(),d.TV.max(),100); ax.plot(x,b0+b1*x,label='Recta manual'); ax.plot(x,simple['intercepto']+simple['coef']['TV']*x,'--',label='Recta entrenada'); ax.legend(); st.pyplot(fig); plt.close(fig)
        st.caption('Los controles manuales son didácticos: no alteran los modelos entrenados ni sus predicciones.')
st.caption('Las entradas se limitan a los rangos observados en el ajuste. El error histórico no garantiza el error de una predicción individual.')

# Explicación del entorno de despliegue (no modifica el modelo entrenado).
with st.expander('¿Cómo funciona la aplicación publicada?'):
    st.write('GitHub conserva el código, datos, métricas y modelos entrenados. Streamlit Community Cloud ejecuta app.py e instala las dependencias de requirements.txt. Python carga los modelos desde resultados/ y transforma las entradas en una predicción. No se requiere Supabase porque no se guardan nuevas observaciones ni historiales. Las predicciones no reentrenan el modelo.')
