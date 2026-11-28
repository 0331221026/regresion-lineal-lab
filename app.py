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
st.subheader('Simulación de una nueva observación')
base={'AT':15.,'V':40.,'AP':1015.,'RH':75.} if caso=='potencia' else {'TV':180.,'radio':35.,'newspaper':15.}
val={}
for k,v in a['rangos'].items():
    etiquetas={'AT':'Temperatura del aire (°C)','V':'Vacío de escape (cm Hg)','AP':'Presión atmosférica (mbar)','RH':'Humedad relativa (%)','TV':'Televisión (miles USD)','radio':'Radio (miles USD)','newspaper':'Periódico (miles USD)'}
    val[k]=st.number_input(etiquetas[k],min_value=float(v['min']),max_value=float(v['max']),value=float(base[k]))
m=cargar_modelo(OUT/f'{caso}.joblib'); st.metric('Predicción (MW)' if caso=='potencia' else 'Predicción (miles de unidades)',f'{m.predict(pd.DataFrame([val]))[0]:.3f}')
st.caption('La estimación es orientativa. Los rangos de entrada se limitan a los valores observados durante el ajuste.')
if caso=='publicidad':
    st.write(f'Equivalente aproximado: {m.predict(pd.DataFrame([val]))[0]*1000:,.0f} unidades vendidas.')
    st.subheader('Recta simple y ajuste manual didáctico')
    d=pd.read_csv(BASE/'Advertising.csv'); simple=a['modelos']['Simple TV']; b0=st.slider('Intercepto',0.,20.,float(simple['intercepto'])); b1=st.slider('Pendiente',-.10,.15,float(simple['coef']['TV']),.001)
    fig,ax=plt.subplots(); ax.scatter(d.TV,d.sales,alpha=.5); x=np.linspace(d.TV.min(),d.TV.max(),100); ax.plot(x,b0+b1*x,label='Recta manual'); ax.plot(x,simple['intercepto']+simple['coef']['TV']*x,'--',label='Recta entrenada'); ax.legend(); st.pyplot(fig)
