"""Original v5.1 data generators for Q1–Q8 and partition checks E1/E2."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def synthetic(q,seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, q, 5]))
    n,p = [(1500,14),(1400,8),(850,112),(1500,14),(1800,26),(2250,25),(3400,6),(1460,4)][q-1]
    x = rng.normal(size=(n,p))
    frame = pd.DataFrame(x,columns=[f"x{i}" for i in range(p)])
    z = rng.normal(size=n)
    if q==1:
        x = rng.uniform(-1,1,(n,p))
        frame[:] = x
        y = (np.sin(x[:, :5]*rng.uniform(2,6,5)+rng.uniform(-1,1,5)).sum(1)
             + np.cos(x[:,5:8]*3).sum(1)+.4*z)
    elif q==2:
        y = np.exp(2+.49*x[:,0]-.48*x[:,1]+.29*x[:,2]+.24*x[:,3]+.19*z)
    elif q==3:
        active = rng.choice(p,7,replace=False)
        y = x[:,active] @ rng.normal(size=7)+1.4*z
    elif q==4:
        # Instrument failures are injected only into fit after splitting.
        y = x[:,:6] @ rng.normal(size=6)+.6*z
    elif q==5:
        y = rng.integers(0,2,n)
        scale = np.where(np.arange(p)%2,1.43,1/1.43)
        frame[:] = x * np.where(y[:,None]==1,scale,1.)
    elif q==6:
        active = rng.choice(p,8,replace=False)
        logit = (x[:,active[:4]]*x[:,active[4:]]).sum(1)*1.6
        y = rng.binomial(1,1/(1+np.exp(-logit)))
    elif q==7:
        site = rng.integers(0,180,n)
        frame["site"] = ["site-"+str(k) for k in site]
        y = 2*x[:,0] - 1.5*x[:,1] + x[:,2] + rng.normal(0,1.8,180)[site] + .55*z
    elif q==8:
        t = np.arange(n)
        day = pd.date_range("2017-01-01",periods=n)
        frame["when"] = day.strftime("%Y-%m-%d")
        y = (3+.003*t + 1.6*np.cos(2*np.pi*t/365.25+rng.uniform(-2,2))
             + 2.2*np.sin(2*np.pi*t/7+rng.uniform(-1,1))+x[:,0]+.5*z)
    else:
        raise ValueError(q)
    frame["target"]=y
    frame=frame.rename_axis("id").reset_index()
    spec={}
    binary=q in (5,6)
    if q==8:
        fit,dev,test = (frame.iloc[a:b].copy() for a,b in [(0,934),(934,1168),(1168,n)])
        spec.update(dev_sampling="temporal",time_column="when")
    else:
        pool,test=train_test_split(frame,test_size=.2,random_state=seed,stratify=y if binary else None)
        fit,dev=train_test_split(pool,test_size=.2,random_state=seed,stratify=pool.target if binary else None)
        if q==4:
            bad=rng.choice(fit.index, int(len(fit)*.045), replace=False)
            fit.loc[bad,"target"] += rng.normal(0,23,len(bad))
    return (fit,dev,test), binary, spec


def data(seed,binary,temporal):
    rng=np.random.default_rng(seed)
    size=1200
    x=rng.normal(size=(size,3))
    if temporal:
        effect=np.convolve(rng.normal(size=size),np.ones(5)/3,mode="same")
    else:
        effect=np.repeat(rng.normal(size=120),10)
    y=x[:,0]-.5*x[:,1]+1.6*x[:,1]*x[:,2]+effect+rng.normal(size=size)*.5
    frame=pd.DataFrame(x,columns=list("xyz"))
    if temporal:
        frame["when"]=pd.date_range("2012-01-01",periods=size).strftime("%Y-%m-%d")
    else:
        frame["site"]=np.arange(size)//10
    frame["target"]=(y>0).astype(int) if binary else y
    df=frame.rename_axis("id").reset_index()
    return df.iloc[:720].copy(),df.iloc[720:960].copy(),df.iloc[960:].copy()
