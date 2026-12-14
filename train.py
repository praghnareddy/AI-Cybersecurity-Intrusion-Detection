"""Train binary classifiers and export the forest for browser inference."""
import argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix

a=argparse.ArgumentParser()
a.add_argument('folder',nargs='?')
a.add_argument('--keras',action='store_true')
a.add_argument('--cv',action='store_true')
a.add_argument('--limit',type=int,default=20000)
args=a.parse_args()
rng=np.random.default_rng(42)
if args.folder:
    files=sorted(f for f in Path(args.folder).iterdir() if f.suffix.lower() in ['.csv','.parquet'])
    def read(f):
        d=pd.read_csv(f) if f.suffix.lower()=='.csv' else pd.read_parquet(f)
        d.columns=d.columns.str.strip()
        return d.rename(columns={c:'Label' for c in d if c.lower()=='label'})
    d=pd.concat([read(f) for f in files],ignore_index=True).dropna(subset=['Label'])
    label=d.pop('Label').astype(str).str.strip().str.lower()
    d=d.drop(columns=[c for c in d if c.lower() in ['flow id','timestamp','source ip','destination ip','src ip','dst ip','attack','category','class']])
    d=d.apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).dropna().drop_duplicates()
    if len(d)>args.limit:
        d,_=train_test_split(d,train_size=args.limit,stratify=label.loc[d.index].isin(['benign','0','0.0']),random_state=42)
    X=d.to_numpy(float)
    y=(~label.loc[d.index].isin(['benign','0','0.0'])).to_numpy(int)
    names=list(d)
    source='Imported data'
else:
    names=['Flow Duration','Total Fwd Packets','Total Backward Packets','Flow Bytes/s','Flow Packets/s','SYN Flag Count','ACK Flag Count','Packet Length Mean']
    n=2400
    y=rng.binomial(1,.25,n)
    duration=rng.lognormal(0,1,n)
    f=1+rng.poisson(8+9*y)
    b=rng.poisson(7-4*y)
    size=rng.lognormal(5.6-.6*y,.7)
    X=np.column_stack([duration*1e6,f,b,(f+b)*size/duration,(f+b)/duration,rng.poisson(.8+2*y),rng.poisson(4-y),size]).round(3)
    y^=(rng.random(n)<.045).astype(int)
    source='Synthetic demo'
if X.shape[1]==0 or len(np.unique(y))!=2: raise ValueError('Check numeric columns and both label classes.')
tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
scale=StandardScaler().fit(X[tr])
z=scale.transform(X)
metrics=[]
def record(name,s):
    pred=s>=0 if name=='Linear SVM' else s>=.5
    metrics.append([name,*[round(float(m(y[te],pred)),5) for m in [accuracy_score,precision_score,recall_score,f1_score]],round(float(roc_auc_score(y[te],s)),5),confusion_matrix(y[te],pred).tolist()])
rf=RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=42,n_jobs=-1).fit(X[tr],y[tr])
scores=rf.predict_proba(X[te])[:,1]
record('Random Forest',scores)
sv=LinearSVC(class_weight='balanced',random_state=42,max_iter=5000).fit(z[tr],y[tr])
record('Linear SVM',sv.decision_function(z[te]))
if args.keras:
    from tensorflow import keras as k
    k.utils.set_random_seed(42)
    model=k.Sequential([k.Input((X.shape[1],)),k.layers.Dense(128,activation='relu'),k.layers.Dropout(.3),k.layers.Dense(64,activation='relu'),k.layers.Dropout(.3),k.layers.Dense(32,activation='relu'),k.layers.Dense(1,activation='sigmoid')])
    model.compile('adam','binary_crossentropy')
    model.fit(z[tr],y[tr],batch_size=256,epochs=30,validation_split=.125,callbacks=[k.callbacks.EarlyStopping(patience=5,restore_best_weights=True),k.callbacks.ReduceLROnPlateau(factor=.5,patience=2,min_lr=1e-6)])
    record('Keras DNN',model.predict(z[te]).ravel())
else:
    nn=MLPClassifier(hidden_layer_sizes=(128,64,32),batch_size=256,max_iter=80,early_stopping=True,random_state=42).fit(z[tr],y[tr])
    record('Neural net (MLP)',nn.predict_proba(z[te])[:,1])
def export(tree):
    t=tree.tree_
    return [[int(t.feature[i]),float(t.threshold[i]),int(t.children_left[i]),int(t.children_right[i])] if l!=-1 else [float(t.value[i,0,1]/t.value[i].sum())] for i,l in enumerate(t.children_left)]
bundle=dict(source=source,n=len(y),test=len(te),names=names,metrics=metrics,importance=rf.feature_importances_.tolist(),trees=[export(t) for t in rf.estimators_],samples=[dict(x=X[i].tolist(),y=int(y[i]),p=float(s)) for i,s in zip(te[:500],scores[:500])])
if args.cv: bundle['cv']=cross_val_score(rf,X[tr],y[tr],cv=5,scoring='accuracy').tolist()
raw=json.dumps(bundle,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
Path('model.json').write_text(raw)
Path('FlowLab.html').write_text(Path('template.html').read_text(encoding='utf8').replace('MODEL_DATA',raw),encoding='utf8')
print(metrics)
