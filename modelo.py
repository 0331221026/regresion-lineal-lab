"""CRISP-DM: potencia eléctrica y ventas publicitarias."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
BASE = Path(__file__).resolve().parent
OUT = BASE / 'resultados'
OUT.mkdir(exist_ok=True)

def metricas(y, p):
    mse = mean_squared_error(y, p)
    return dict(MSE=mse, RMSE=np.sqrt(mse), MAE=mean_absolute_error(y,p), R2=r2_score(y,p))

def guardar(fig, nombre):
    fig.tight_layout(); fig.savefig(OUT / (nombre+'.png'), dpi=180); plt.close(fig)

def correlacion(df, nombre):
    c=df.corr(); fig, ax=plt.subplots(figsize=(6.4,4.6)); im=ax.imshow(c,vmin=-1,vmax=1,cmap='RdBu_r')
    ax.set_xticks(range(len(c)),c.columns,rotation=25,ha='right'); ax.set_yticks(range(len(c)),c.columns)
    for i in range(len(c)):
        for j in range(len(c)): ax.text(j,i,f'{c.iloc[i,j]:.2f}',ha='center',va='center',color='white' if abs(c.iloc[i,j])>.7 else 'black')
    fig.colorbar(im,ax=ax); guardar(fig,nombre)

def diagnostico(y,p,nombre,unidad):
    fig, ax=plt.subplots(1,2,figsize=(9,3.6)); ax[0].scatter(y,p,s=9,alpha=.4)
    lo=min(min(y),min(p)); hi=max(max(y),max(p)); ax[0].plot([lo,hi],[lo,hi],'r--'); ax[0].set(xlabel=f'Real ({unidad})',ylabel=f'Predicho ({unidad})',title='Real vs. predicho')
    ax[1].scatter(p,y-p,s=9,alpha=.4); ax[1].axhline(0,color='red',ls='--'); ax[1].set(xlabel=f'Predicho ({unidad})',ylabel=f'Residuo ({unidad})',title='Residuos vs. predicción'); guardar(fig,nombre)

def potencia():
    # Comprensión y preparación: primera hoja, duplicados exactos, sin imputación.
    raw=pd.read_excel(BASE/'Folds5x2_pp.ods',sheet_name=0,engine='odf')
    df=raw.drop_duplicates(); cols=['AT','V','AP','RH']; X=df[cols]; y=df.PE
    assert not df.isna().any().any()
    dev, test, yd, yt=train_test_split(X,y,test_size=.2,random_state=42)
    tr, val, yr, yv=train_test_split(dev,yd,test_size=.2,random_state=42)
    candidatos={'Promedio':(DummyRegressor(strategy='mean'),cols),'Simple AT':(LinearRegression(),['AT']),'Múltiple':(LinearRegression(),cols)}
    resultados={}
    for nombre,(m,c) in candidatos.items():
        m.fit(tr[c],yr); resultados[nombre]={'train':metricas(yr,m.predict(tr[c])),'val':metricas(yv,m.predict(val[c]))}
    elegido=min(resultados,key=lambda n:resultados[n]['val']['RMSE'])
    modelo,c=candidatos[elegido]; modelo.fit(dev[c],yd); p=modelo.predict(test[c]); nueva=pd.DataFrame([dict(AT=15.,V=40.,AP=1015.,RH=75.)])
    correlacion(pd.concat([tr,yr],axis=1),'potencia_correlacion'); diagnostico(yt,p,'potencia_diagnostico','MW')
    fig,ax=plt.subplots(1,2,figsize=(9,3.6)); ax[0].scatter(tr.AT,yr,s=5,alpha=.2); simple=candidatos['Simple AT'][0]; xx=np.linspace(tr.AT.min(),tr.AT.max(),100); ax[0].plot(xx,simple.predict(pd.DataFrame({'AT':xx})),color='red'); ax[0].set(xlabel='Temperatura (°C)',ylabel='Potencia (MW)',title='Regresión simple (entrenamiento)'); ax[1].hist(yt-p,bins=35); ax[1].set(xlabel='Residuo (MW)',ylabel='Frecuencia',title='Distribución de residuos (test)'); guardar(fig,'potencia_recta_residuos')
    joblib.dump(modelo,OUT/'potencia.joblib'); pd.DataFrame({'real':yt,'predicho':p,'residuo':yt-p}).to_csv(OUT/'potencia_predicciones.csv',index=False)
    return dict(original=len(raw),duplicados=int(raw.duplicated().sum()),n=len(df),nulos=int(raw.isna().sum().sum()),split=[len(tr),len(val),len(dev),len(test)],corr=pd.concat([tr,yr],axis=1).corr().to_dict(),modelos=resultados,elegido=elegido,dev=metricas(yd,modelo.predict(dev[c])),test=metricas(yt,p),coef=dict(zip(c,modelo.coef_)),intercepto=modelo.intercept_,prediccion=float(modelo.predict(nueva[c])[0]),rangos=dev.agg(['min','max']).to_dict(),residuo_medio=float((yt-p).mean()))

def publicidad():
    raw=pd.read_csv(BASE/'Advertising.csv'); df=raw.drop(columns=['Unnamed: 0']); cols=['TV','radio','newspaper']; X=df[cols]; y=df.sales
    assert not df.isna().any().any()
    tr,te,yr,yt=train_test_split(X,y,test_size=.2,random_state=42)
    resultados={}; modelos={}
    for nombre,c in [('Simple TV',['TV']),('Múltiple',cols)]:
        m=LinearRegression().fit(tr[c],yr); modelos[nombre]=m
        resultados[nombre]=dict(train=metricas(yr,m.predict(tr[c])),test=metricas(yt,m.predict(te[c])),coef=dict(zip(c,m.coef_)),intercepto=m.intercept_)
    simple=modelos['Simple TV']; m=modelos['Múltiple']; p=m.predict(te); nueva=pd.DataFrame([dict(TV=180.,radio=35.,newspaper=15.)]); correlacion(pd.concat([tr,yr],axis=1),'publicidad_correlacion'); diagnostico(yt,p,'publicidad_diagnostico','miles de unidades')
    fig,ax=plt.subplots(figsize=(7,4)); ax.scatter(tr.TV,yr,label='Entrenamiento',alpha=.65); ax.scatter(te.TV,yt,label='Prueba',alpha=.8); xx=np.linspace(X.TV.min(),X.TV.max(),100); ax.plot(xx,simple.predict(pd.DataFrame({'TV':xx})),color='red',label='Recta ajustada'); ax.set(xlabel='TV (miles USD)',ylabel='Ventas (miles de unidades)'); ax.legend(); guardar(fig,'publicidad_recta')
    joblib.dump(m,OUT/'publicidad.joblib'); pd.DataFrame({'real':yt,'predicho':p,'residuo':yt-p}).to_csv(OUT/'publicidad_predicciones.csv',index=False)
    return dict(n=len(raw),nulos=int(raw.isna().sum().sum()),duplicados=int(raw.duplicated().sum()),split=[len(tr),len(te)],corr=pd.concat([tr,yr],axis=1).corr().to_dict(),modelos=resultados,prediccion=float(m.predict(nueva)[0]),rangos=tr.agg(['min','max']).to_dict())

if __name__=='__main__':
    r={'potencia':potencia(),'publicidad':publicidad()}; (OUT/'metricas.json').write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(r,indent=2,ensure_ascii=False))
