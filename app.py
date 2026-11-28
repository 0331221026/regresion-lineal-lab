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
        if fase in ['train','val','test']: filas.append({'Modelo':nombre,'Conjunto':fase,**met})
if caso=='potencia': filas.extend([{'Modelo':'Final','Conjunto':f,**a[f]} for f in ['dev','test']])
st.dataframe(pd.DataFrame(filas).rename(columns={'R2':'R²'}),hide_index=True)
st.caption('Train = entrenamiento; val = validación; dev = desarrollo; test = prueba. MSE y RMSE penalizan los errores grandes, MAE indica el error absoluto medio y R² la proporción de variación explicada.')
st.image(str(OUT/f'{caso}_correlacion.png')); st.image(str(OUT/f'{caso}_diagnostico.png'))
st.subheader('Interpretación de los errores de predicción')
unidad='MW' if caso=='potencia' else 'miles de unidades'
st.markdown(f"""Un residuo es la diferencia entre el dato real y el estimado (real − predicho). Si es positivo, el modelo subestimó el resultado; si es negativo, lo sobreestimó.

- **MAE:** promedio de los errores absolutos; indica cuánto se desvía una predicción en promedio, en {unidad}.
- **MSE:** promedio de los errores elevados al cuadrado; penaliza especialmente los errores grandes y tiene unidades al cuadrado.
- **RMSE:** raíz del MSE; vuelve a la unidad original ({unidad}) y es más sensible a errores grandes que el MAE.
- **R²:** proporción de variación de los datos explicada por el modelo; no es el porcentaje de predicciones exactas.""")
comparar=[('Modelo final de potencia',a['dev'],a['test'])] if caso=='potencia' else [(nombre,res['train'],res['test']) for nombre,res in a['modelos'].items()]
for nombre,ent,pr in comparar:
    st.markdown(f'**{nombre}**')
    st.write(f"MAE en prueba = {pr['MAE']:.3f} {unidad}; RMSE = {pr['RMSE']:.3f} {unidad}; MSE = {pr['MSE']:.3f}; R² = {pr['R2']:.4f} ({pr['R2']:.2%} de variación explicada). El R² cambia {(pr['R2']-ent['R2'])*100:+.2f} puntos porcentuales y el RMSE cambia {(pr['RMSE']/ent['RMSE']-1)*100:+.2f}% respecto al ajuste. No existe una diferencia máxima universal; se debe analizar junto con el tamaño del error y el contexto.")
if caso=='publicidad':
    simple=a['modelos']['Simple TV']; multiple=a['modelos']['Múltiple']
    st.write(f"Con las mismas 40 observaciones de prueba, el modelo múltiple reduce el RMSE en {(1-multiple['test']['RMSE']/simple['test']['RMSE'])*100:.2f}% respecto al simple. Por ello, es preferible para estimar ventas cuando se conocen los tres presupuestos.")
    st.image(str(OUT/'publicidad_recta.png'),caption='Recta simple: TV frente a ventas')
    # Comparación de residuos del mismo conjunto de prueba, sin volver a ajustar el modelo.
    from sklearn.model_selection import train_test_split
    d=pd.read_csv(BASE/'Advertising.csv'); _,te=train_test_split(d,test_size=.2,random_state=42)
    p0=simple['intercepto']+simple['coef']['TV']*te.TV
    p1=cargar_modelo(OUT/'publicidad.joblib').predict(te[['TV','radio','newspaper']])
    st.dataframe(pd.DataFrame({'Ventas reales':te.sales,'Predicción simple':p0,'Error simple':te.sales-p0,'Predicción múltiple':p1,'Error múltiple':te.sales-p1}).head(8).round(3),hide_index=True)
else:
    st.image(str(OUT/'potencia_recta_residuos.png'))
    st.dataframe(pd.read_csv(OUT/'potencia_predicciones.csv').head(8).round(3),hide_index=True)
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
    st.write('Es la potencia que el modelo estima para estas condiciones de operación, no una lectura real de la planta.')
else:
    t1,t2=st.tabs(['Regresión lineal simple (solo TV)','Regresión lineal múltiple (TV, radio y periódico)'])
    with t1:
        st.markdown('Este modelo utiliza exclusivamente el gasto en TV. Por cada mil dólares adicionales, estima aproximadamente 46.53 unidades adicionales vendidas. No considera radio ni periódico.')
        val=entradas(['TV'],'simple_'); b0=simple['intercepto']; coef=simple['coef']; pred=b0+coef['TV']*val['TV']
        mostrar_ecuacion(b0,coef,val); st.metric('Ventas estimadas · modelo simple',f'{pred:.3f} miles de unidades'); st.write(f'Equivalente aproximado: {pred*1000:,.0f} unidades vendidas.')
    with t2:
        st.markdown('Este modelo incorpora tres canales. Cada coeficiente representa el cambio estimado al aumentar ese presupuesto en mil dólares, manteniendo los demás constantes. No demuestra causalidad ni rentabilidad.')
        val=entradas(['TV','radio','newspaper'],'multi_'); m=cargar_modelo(OUT/'publicidad.joblib'); pred=float(m.predict(pd.DataFrame([val]))[0]); mostrar_ecuacion(multiple['intercepto'],multiple['coef'],val)
        st.metric('Ventas estimadas · modelo múltiple',f'{pred:.3f} miles de unidades'); st.write(f'Equivalente aproximado: {pred*1000:,.0f} unidades vendidas.')
    with st.expander('Recta simple y ajuste manual didáctico'):
        d=pd.read_csv(BASE/'Advertising.csv'); b0=st.slider('Intercepto manual',0.,20.,float(simple['intercepto'])); b1=st.slider('Pendiente manual',-.10,.15,float(simple['coef']['TV']),.001)
        fig,ax=plt.subplots(); ax.scatter(d.TV,d.sales,alpha=.5); x=np.linspace(d.TV.min(),d.TV.max(),100); ax.plot(x,b0+b1*x,label='Recta manual'); ax.plot(x,simple['intercepto']+simple['coef']['TV']*x,'--',label='Recta entrenada'); ax.legend(); st.pyplot(fig); plt.close(fig)
        st.caption('Los controles manuales son didácticos: no alteran los modelos entrenados ni sus predicciones.')
st.caption('Las entradas se limitan a los rangos observados en el ajuste. El error histórico no garantiza el error de una predicción individual.')

# Explicación del entorno de despliegue (no modifica el modelo entrenado).
with st.expander('¿Cómo funciona la aplicación publicada?'):
    st.write('GitHub conserva el código, datos, métricas y modelos entrenados. Streamlit Community Cloud ejecuta app.py e instala las dependencias de requirements.txt. Python carga los modelos desde resultados/ y transforma las entradas en una predicción. No se requiere Supabase porque no se guardan nuevas observaciones ni historiales. Las predicciones no reentrenan el modelo.')
