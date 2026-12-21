#!/usr/bin/env python3
"""Seeded reproduction of four LFDR figures, reconstructed and checked against archived outputs."""
import argparse
from pathlib import Path
import os
# Single-threaded BLAS reduces runtime for small matrix operations and limits roundoff variations.
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, gamma
from scipy.optimize import minimize
from scipy.special import expit, softmax
from scipy.interpolate import CubicSpline

def basis(x,lo,hi,knots=3):
    t=(np.asarray(x)-lo)/max(hi-lo,1e-10)
    return np.column_stack([np.ones_like(t),t,t*t,t*t*t]+
                           [np.maximum(t-k,0)**3 for k in np.linspace(0,1,knots+2)[1:-1]])

def fit_prior(y,s,ridge,sbar):
    def nll(p,yy,ss):
        A,B,C,mu,lt=p; tau=np.exp(lt); x=ss/sbar
        eta=A*x*x+B*x+C
        return -np.logaddexp(-np.logaddexp(0,-eta)+norm.logpdf(yy,0,ss),
                             -np.logaddexp(0,eta)+norm.logpdf(yy,mu,np.sqrt(ss*ss+tau*tau))).sum()
    def obj(p): return nll(p,y,s)+ridge*np.dot(p[:3],p[:3])/2
    res=minimize(obj,[0,0,np.log(.67/.33),.027,np.log(.02)],method='L-BFGS-B',
                 bounds=[(-30,30)]*3+[(-.1,.15),(np.log(.002),np.log(.1))],
                 options={'maxiter':5000,'ftol':1e-12})
    return res.x,nll

def fit_npmle(y,s,K=81,maxit=300,tol=2e-6):
    g=np.linspace(0,max(float(y.max()),.03),K)
    L=norm.pdf((y[:,None]-g)/s[:,None])/s[:,None]
    w=np.ones(K)/K; old=-1e99
    for _ in range(maxit):
        den=L@w
        wn=(L*w/np.maximum(den[:,None],1e-300)).mean(0)
        wn/=wn.sum()
        ll=np.log(np.maximum(L@wn,1e-300)).sum()
        if abs(ll-old)<tol*(1+abs(ll)):
            w=wn; break
        w,old=wn,ll
    return g,w

def scores(y,s,g,w):
    L=norm.pdf((y[:,None]-g)/s[:,None])/s[:,None]
    P=L*w/np.maximum((L@w)[:,None],1e-300)
    return (P@g)/s,P[:,0]

def fit_class(obs,syn,lam=.5,mnull=10,cap=False):
    capval=float(np.max(syn))
    if cap: obs=np.minimum(obs,capval); syn=np.minimum(syn,capval)
    x=np.r_[obs,syn]; z=np.r_[np.zeros(len(obs)),np.ones(len(syn))]
    wt=np.r_[np.ones(len(obs)),np.full(len(syn),1/((1-lam)*mnull))]
    lo,hi=x.min(),x.max()
    X=basis(x,lo,hi); be=np.zeros(X.shape[1])
    for _ in range(35):
        p=expit(np.clip(X@be,-30,30)); v=wt*p*(1-p)
        H=X.T@(v[:,None]*X)+1e-7*np.eye(X.shape[1])
        grad=X.T@(wt*(z-p))-1e-7*be
        step=np.linalg.solve(H,grad); be+=step
        if np.max(np.abs(step))<1e-7: break
    return (lo,hi,be,capval if cap else None)

def predict_class(fit,x):
    lo,hi,be,cap=fit
    if cap is not None: x=np.minimum(x,cap)
    p=expit(np.clip(basis(x,lo,hi)@be,-30,30))
    return p/np.maximum(1-p,1e-12)

def oracle_fit(stat,q):
    lo,hi=stat.min(),stat.max()
    X=basis(stat,lo,hi)
    beta=np.linalg.solve(X.T@X+1e-5*np.eye(X.shape[1]),X.T@q)
    return lo,hi,beta

def oracle_predict(fit,x):
    lo,hi,beta=fit
    return np.clip(basis(x,lo,hi)@beta,0,1)

ROOT = Path(__file__).resolve().parent
FIG1_SEED = 20260807
CV_SEED = 20260830
SIM_SEED = 30303

def standardized_npmle(z, K=401):
    """Fixed-grid convex mixture likelihood, solved by active-set expansion."""
    g = np.linspace(0, max(z), K)
    L = np.exp(-0.5*(z[:,None]-g)**2)
    idx = np.array([0]); w = np.ones(1)
    for _ in range(100):
        grad = L.T @ (1/(L[:,idx]@w))
        j = int(np.argmax(grad))
        if grad[j]-len(z) < 1e-6: break
        if j not in idx:
            idx = np.r_[idx,j]; w = np.r_[w*(1-1e-4),1e-4]
        A = L[:,idx]
        def obj(x):
            den = A@x
            return -np.log(den).sum(), -A.T@(1/den)
        res = minimize(obj,w,jac=True,method='SLSQP',
                       bounds=[(0,1)]*len(w),
                       constraints=[dict(type='eq',fun=lambda x:x.sum()-1,
                                         jac=lambda x:np.ones(len(x)))],
                       options=dict(ftol=1e-13,maxiter=1000))
        w=res.x; keep=w>1e-9; idx=idx[keep]; w=w[keep]; w/=w.sum()
    full=np.zeros(K); full[idx]=w
    gap=(L.T@(1/(L@full))).max()-len(z)
    if gap>1e-5: raise RuntimeError(f'NPMLE directional derivative gap {gap}')
    return g,full

def standard_scores(z,g,w):
    nz=w>0; g,w=g[nz],w[nz]
    p=softmax(-.5*(z[:,None]-g)**2+np.log(w),axis=1)
    return p@g,p[:,g==0].sum(axis=1)

def natural_classifier(obs,syn,m=1000,lam=.5):
    """Natural cubic spline (five equally spaced interior knots)."""
    x=np.r_[obs,syn]; knots=np.linspace(x.min(),x.max(),7)
    basis=CubicSpline(knots,np.eye(7),bc_type='natural')
    X=basis(x); wt=np.r_[np.ones(len(obs)),np.full(len(syn),1/((1-lam)*m))]
    label=np.r_[np.zeros(len(obs)),np.ones(len(syn))]
    beta=np.zeros(7)
    for _ in range(100):
        p=expit(X@beta)
        H=X.T@((wt*p*(1-p))[:,None]*X)
        step=np.linalg.lstsq(H,X.T@(wt*(label-p)),rcond=1e-10)[0]
        beta+=np.clip(step,-10,10)
        if np.max(abs(step))<1e-8: break
    def evaluate(x):
        c=np.clip(expit(basis(x)@beta),1e-10,1-1e-10)
        return c/(1-c)
    return evaluate

def plot_fig1(frame,out):
    for stat, col, label, filename in [
        ('efron_lfdr','estimated_lfdr_efron',"Efron's Bayesian lfdr",'figure1a_npmle_efron_lfdr'),
        ('posterior_mean_scaled','estimated_lfdr_posterior_mean',r'$\delta$ (posterior mean of $\theta/\sigma$)','figure1b_npmle_posterior_mean')]:
        fig,ax=plt.subplots(figsize=(6.5,5.1))
        x,y=frame[stat].to_numpy(),frame[col].to_numpy()
        ax.scatter(x,y,s=30)
        if stat=='efron_lfdr':
            ax.plot([0,1],[0,1],'--',color='C0',lw=1); ax.set_xlim(0,1)
        else:
            i=np.argsort(x)[-23]; ax.hlines(y[i],0,x[i],color='C0',linestyle=':',lw=1.2)
            ax.scatter(x[i],y[i],color='C1',s=55,zorder=4)
            ax.annotate('23rd largest posterior mean',(x[i],y[i]),xytext=(8,8),textcoords='offset points',fontsize=9.5)
            ax.set_xlim(0,x.max()*1.05)
        ax.set_ylim(bottom=0);ax.set_xlabel(label);ax.set_ylabel('estimated frequentist lfdr')
        ax.tick_params(labelsize=10);ax.xaxis.label.set_size(10);ax.yaxis.label.set_size(10)
        fig.tight_layout();fig.savefig(out/(filename+'.png'),dpi=320);plt.close(fig)

def run_fig1(out):
    d=pd.read_csv(ROOT/'inputs/figure1_firms.csv')
    # Historical z saved at full precision, checked against Y/sigma.
    z=d.z.to_numpy(); assert np.allclose(z,d.Y/d.sigma,rtol=1e-12)
    g,w=standardized_npmle(z)
    pm,ef=standard_scores(z,g,w)
    m=1000; synz=np.random.default_rng(FIG1_SEED).normal(size=int((z<0).sum())*m)
    sp,se=standard_scores(synz,g,w)
    pmfit=natural_classifier(pm,sp); effit=natural_classifier(ef,se)
    frame=d.assign(posterior_mean_scaled=pm,efron_lfdr=ef,
                   estimated_lfdr_posterior_mean=pmfit(pm),estimated_lfdr_efron=effit(ef))
    frame.to_csv(out/'figure1_firm_results.csv',index=False)
    pd.DataFrame(dict(mu_support=g,mass=w)).to_csv(out/'figure1_npmle_grid.csv',index=False)
    plot_fig1(frame,out)
    i=np.argsort(pm)[-23]
    print('23rd largest PM firm, score, lfdr:',d.firm_id[i],pm[i],frame.estimated_lfdr_posterior_mean[i],flush=True)

def fit_cv(out,y,s):
    sbar=s.mean(); shape,_,scale=gamma.fit(s,floc=0)
    rng=np.random.default_rng(CV_SEED); perm=rng.permutation(len(s))
    folds=np.empty(len(s),int)
    for k,idx in enumerate(np.array_split(perm,5)): folds[idx]=k
    cv=[]
    for ridge in [.02,.05,.1,.2,.5,1,2,5,10,20]:
        for k in range(5):
            train=folds!=k;test=~train
            pars,nll=fit_prior(y[train],s[train],ridge,sbar)
            cv.append(dict(ridge=ridge,fold=k+1,heldout_nll_per_obs=nll(pars,y[test],s[test])/test.sum()))
    cv=pd.DataFrame(cv);cv.to_csv(out/'ridge_5fold_cv_fold_results.csv',index=False)
    summary=cv.groupby('ridge').heldout_nll_per_obs.agg(['mean','std']).reset_index()
    summary['se']=summary['std']/np.sqrt(5);summary.to_csv(out/'ridge_5fold_cv_summary.csv',index=False)
    best=float(summary.loc[summary['mean'].idxmin(),'ridge'])
    pars,_=fit_prior(y,s,best,sbar)
    A,B,C,mu,lt=pars; tau=np.exp(lt)
    pd.DataFrame([dict(ridge=best,scaled_A=A,scaled_B=B,C=C,raw_a=A/sbar**2,raw_b=B/sbar,
                       mu=mu,tau=tau,sigma_mean=sbar,gamma_shape=shape,gamma_rate=1/scale)]).to_csv(out/'fitted_conditional_prior.csv',index=False)
    print('CV ridge, fitted coefficients, alternative:',best,A,B,C,mu,tau,flush=True)
    return pars

def plot_sim(frame,stat,out,min_count):
    plot=frame[frame.n_reps>=min_count]
    x=plot.delta.to_numpy()
    fig,ax=plt.subplots(figsize=(7.2,5.2))
    ax.fill_between(x,plot.estimated_p05.to_numpy(),plot.estimated_p95.to_numpy(),color='C0',alpha=.2,linewidth=0)
    ax.fill_between(x,plot.true_p05.to_numpy(),plot.true_p95.to_numpy(),color='C1',alpha=.10,linewidth=0)
    ax.plot(x,plot.estimated_mean,color='C0',label='Estimated lfdr mean',lw=1.6)
    ax.plot(x,plot.estimated_median,'--',color='C1',label='Estimated lfdr median',lw=1.1)
    ax.plot(x,plot.true_mean,color='C2',label='True lfdr',lw=1.6)
    ax.set_ylim(0,1.05);ax.set_ylabel('Frequentist lfdr')
    ax.set_xlabel('Normalized posterior mean' if stat=='posterior_mean' else "Efron's Bayesian lfdr")
    ax.set_title('Conditional prior + capped synthetic-null spline')
    ax.legend(loc='upper right' if stat=='posterior_mean' else 'upper left',frameon=False,fontsize=9)
    fig.tight_layout();fig.savefig(out/f'{stat}_capped.png',dpi=320);plt.close(fig)

def run_sim(out,reps):
    df=pd.read_csv(ROOT/'inputs/kline_108_firm_Y_sigma.csv')
    y,s=df.Y.to_numpy(),df.sigma.to_numpy(); sbar=s.mean()
    A,B,C,mu,lt=fit_cv(out,y,s);tau=np.exp(lt)
    pi=lambda ss:expit(A*(ss/sbar)**2+B*(ss/sbar)+C)
    grids={'posterior_mean':np.linspace(0,7,121),'efron':np.linspace(0,.95,121)}
    est={k:[] for k in grids}; truth={k:[] for k in grids}
    rng=np.random.default_rng(SIM_SEED)
    for r in range(reps):
        ss=rng.choice(s,size=1000,replace=True)
        isnull=rng.random(1000)<pi(ss)
        theta=np.where(isnull,0,rng.normal(mu,tau,1000))
        yy=theta+ss*rng.normal(size=1000)
        p0=pi(ss); f0=norm.pdf(yy,0,ss); f1=norm.pdf(yy,mu,np.sqrt(ss**2+tau**2))
        q=p0*f0/np.maximum(p0*f0+(1-p0)*f1,1e-300)
        g,w=fit_npmle(yy,ss);pm,ef=scores(yy,ss,g,w)
        syns=np.repeat(ss[yy<0],10);syny=syns*rng.normal(size=len(syns))
        sp,se=scores(syny,syns,g,w)
        for stat,obs,syn in [('posterior_mean',pm,sp),('efron',ef,se)]:
            grid=grids[stat]; valid=(grid>=obs.min())&(grid<=obs.max())
            oracle=oracle_fit(obs,q); actual=np.full(len(grid),np.nan)
            actual[valid]=oracle_predict(oracle,grid[valid]);truth[stat].append(actual)
            fit=fit_class(obs,syn,cap=True);curve=np.full(len(grid),np.nan)
            curve[valid]=predict_class(fit,grid[valid]);est[stat].append(curve)
        if (r+1)%100==0: print(f'{r+1}/{reps} replications',flush=True)
    import warnings
    for stat,grid in grids.items():
        a=np.asarray(est[stat]);b=np.asarray(truth[stat]);count=np.isfinite(a).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            frame=pd.DataFrame(dict(delta=grid,estimated_mean=np.nanmean(a,axis=0),
                estimated_median=np.nanmedian(a,axis=0),estimated_p05=np.nanquantile(a,.05,axis=0),
                estimated_p95=np.nanquantile(a,.95,axis=0),true_mean=np.nanmean(b,axis=0),
                true_p05=np.nanquantile(b,.05,axis=0),true_p95=np.nanquantile(b,.95,axis=0),n_reps=count))
        frame.to_csv(out/f'{stat}_capped_curves.csv',index=False)
        plot_sim(frame,stat,out,min_count=max(1,int(.2*reps)))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['all','figure1','simulation'],default='all')
    ap.add_argument('--reps',type=int,default=1000)
    ap.add_argument('--out',type=Path,default=ROOT/'reproduced')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.reps<1: ap.error('--reps must be positive')
    if a.mode in ('all','figure1'):run_fig1(a.out)
    if a.mode in ('all','simulation'):run_sim(a.out,a.reps)
if __name__=='__main__':main()
