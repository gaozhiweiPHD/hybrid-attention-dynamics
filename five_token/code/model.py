"""One fixed delta rule for continuous and normalized residual-layer dynamics."""
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import null_space

ROOT=Path(__file__).resolve().parents[1]
ALPHAS=[0.,.405,1.]
def matrix(x):
    delta=.5-.30*np.tanh(2*x[1])
    return .8*(np.eye(len(x))-delta*np.outer(x,x)),delta
def point(theta,psi):
    return np.array([np.cos(theta),np.sin(theta)*np.cos(psi),np.sin(theta)*np.sin(psi)])
def initial():
    return np.array([[1.,0,0],point(.9,1.5),point(np.pi-.45,0),point(1.8,-1.1),point(2.2,1.5)])
def outputs(X,alpha):
    n,d=X.shape;M=np.zeros((d,d),dtype=X.dtype);V=np.zeros_like(X)
    for i,x in enumerate(X):
        A,b=matrix(x);M=A@M+b*np.outer(x,x)
        score=X[:i+1]@x;w=np.exp(score-score.real.max());w/=w.sum()
        V[i]=alpha*(M.T@x)+(1-alpha)*(w@X[:i+1])
    return V
def field(X,alpha):
    V=outputs(X,alpha);F=V-(X*V).sum(axis=1)[:,None]*X;F[0]=0
    return F
def integrate(X0,alpha,T,t_eval=None,method='LSODA'):
    n,d=X0.shape
    def rhs(t,z):
        X=z.reshape(n,d);X=X/np.linalg.norm(X,axis=1)[:,None]
        return field(X,alpha).ravel()
    if t_eval is None:t_eval=np.unique(np.r_[np.linspace(0,min(T,80),1001),np.geomspace(.001,T,1600),T])
    sol=solve_ivp(rhs,(0,T),X0.ravel(),method=method,rtol=3e-11,atol=3e-13,t_eval=t_eval)
    assert sol.success,sol.message
    Y=sol.y.T.reshape(-1,n,d);drift=float(abs(np.linalg.norm(Y,axis=2)-1).max())
    Y/=np.linalg.norm(Y,axis=2)[:,:,None]
    return sol.t,Y,drift
def tangent_jacobian(X,alpha):
    n,d=X.shape;B=np.zeros((n*d,(n-1)*(d-1)))
    for i in range(1,n):B[i*d:(i+1)*d,(i-1)*(d-1):i*(d-1)]=null_space(X[i:i+1])
    J=np.column_stack([B.T@(field(X.astype(complex)+1j*1e-25*B[:,j].reshape(n,d),alpha).imag/1e-25).ravel() for j in range(B.shape[1])])
    Jfd=np.column_stack([B.T@((field(X+1e-6*B[:,j].reshape(n,d),alpha)-field(X-1e-6*B[:,j].reshape(n,d),alpha))/(2e-6)).ravel() for j in range(B.shape[1])])
    return J,float(abs(J-Jfd).max())
