import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========= PREPROCESS ========== #
def preprocess_dataframe(df_raw):
    df = df_raw.copy()
    df = pd.get_dummies(df, columns=["month","day"], drop_first=True)
    df = df.apply(pd.to_numeric, errors="coerce")
    df.dropna(inplace=True)

    y = np.log1p(df["area"].values)
    X = df.drop(columns=["area"]).values.astype(float)
    cols = df.drop(columns=["area"]).columns.to_numpy()
    return X,y,cols

def train_test_split(X,y,test_size=0.2,r=42):
    rng=np.random.RandomState(r)
    idx=rng.permutation(len(X))
    cut=int(len(X)*test_size)
    return X[idx[cut:]],X[idx[:cut]],y[idx[cut:]],y[idx[:cut]]

def standardize(Xtr,Xts):
    mean=Xtr.mean(axis=0)
    std =Xtr.std(axis=0); std[std==0]=1
    return (Xtr-mean)/std,(Xts-mean)/std,mean,std

def add_bias(X): return np.c_[np.ones((X.shape[0],1)),X]
def rmse(a,b):   return np.sqrt(((a-b)**2).mean())
def r2_score(a,b):
    return 1 - np.sum((a-b)**2)/np.sum((a-a.mean())**2)

def classification(y_true,y_pred):
    tp=np.sum((y_true==1)&(y_pred==1))
    fp=np.sum((y_true==0)&(y_pred==1))
    fn=np.sum((y_true==1)&(y_pred==0))
    prec=tp/(tp+fp+1e-9)
    rec =tp/(tp+fn+1e-9)
    f1=2*prec*rec/(prec+rec+1e-9)
    return prec,rec,f1

# ========= TRAIN ========== #
def main():
    print("[1] Loading data")
    df=pd.read_csv("forestfires.csv")

    print("[2] Preprocessing")
    X,ylog,cols=preprocess_dataframe(df)

    Xtr,Xts,ytr_log,yts_log=train_test_split(X,ylog)

    print("[3] Standardizing")
    Xtr_s,Xts_s,mean,std=standardize(Xtr,Xts)

    print("[4] Training model...")
    lam=1e-6
    Xb=add_bias(Xtr_s)
    w=np.linalg.inv(Xb.T@Xb+lam*np.eye(Xb.shape[1]))@(Xb.T@ytr_log)

    # Predictions real scale
    Ytr=np.expm1(Xb@w)
    Yts=np.expm1(add_bias(Xts_s)@w)
    Yrtr=np.expm1(ytr_log)
    Yrts=np.expm1(yts_log)

    # Metrics
    train_rmse=rmse(Yrtr,Ytr)
    test_rmse =rmse(Yrts,Yts)
    train_r2  =r2_score(Yrtr,Ytr)
    test_r2   =r2_score(Yrts,Yts)

    # Classification
    thresh=5
    ytrue=(Yrts>=thresh).astype(int)
    ypred=(Yts>=thresh).astype(int)
    precision,recall,f1=classification(ytrue,ypred)

    print("\n📌 Model Results")
    print(f"Train RMSE: {train_rmse:.3f}")
    print(f"Test  RMSE: {test_rmse:.3f}")
    print(f"Train R² :  {train_r2:.3f}")
    print(f"Test  R² :  {test_r2:.3f}")
    print(f"Precision: {precision:.3f}  Recall:{recall:.3f}  F1:{f1:.3f}")

    print("\n💾 Saving model → forest_fire_model.npz")
    np.savez("forest_fire_model.npz", w=w,mean=mean,std=std,
             feature_columns=cols,threshold=thresh,
             train_rmse=train_rmse,test_rmse=test_rmse,
             train_r2=train_r2,test_r2=test_r2,
             precision=precision,recall=recall,f1=f1)

    print("✔ Model saved.")
    print("\nRun 👉 streamlit run app.py")

if __name__=="__main__":
    main()
