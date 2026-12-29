"""Numerically verify the same delta rule and X0 at increasing mixing fractions."""
import json
import numpy as np
from model import ROOT,ALPHAS,initial,integrate,field,tangent_jacobian

def main():
    (ROOT/'data').mkdir(exist_ok=True)
    report={'common':{}};data={'X0':initial()};cases=[]
    for j,alpha in enumerate(ALPHAS):
        X0=initial();T=6000. if j==1 else 300.
        t,Y,drift=integrate(X0,alpha,T)
        err=np.linalg.norm(Y-Y[-1],axis=2).max(axis=1)
        res=np.array([np.linalg.norm(field(X,alpha),axis=1).max() for X in Y])
        sv=np.linalg.svd(Y,compute_uv=False)
        J,jcheck=tangent_jacobian(Y[-1],alpha);ev=np.linalg.eigvals(J);nz=abs(ev)>1e-7
        rank=int(np.sum(sv[-1]>1e-8));assert rank==[1,2,1][j]
        assert res[-1]<1e-12 and max(ev[nz].real)<0 and jcheck<1e-7
        assert sum(~nz)==(1 if j==1 else 0)
        tc=np.linspace(0,80,161)
        _,YL,_=integrate(X0,alpha,80,tc);_,YD,_=integrate(X0,alpha,80,tc,'DOP853')
        discrepancy=float(abs(YL-YD).max());assert discrepancy<1e-7
        for name,value in [('t',t),('X',Y),('error',err),('residual',res),('sv',sv)]:data[f'case{j}_{name}']=value
        rec={'alpha':alpha,'rank':rank,'terminal_singular_values':sv[-1].tolist(),
             'terminal_full_residual':float(res[-1]),'terminal_state':Y[-1].tolist(),
             'zero_eigenvalues':int(sum(~nz)),'max_stable_eigenvalue':float(max(ev[nz].real)),
             'sphere_drift':drift,'jacobian_check':jcheck,'integrator_crosscheck':discrepancy,
             'initial_to_limit_angles_degrees':np.rad2deg(np.arccos(np.clip(np.sum(X0*Y[-1],axis=1),-1,1))).tolist()}
        cases.append(rec);print(json.dumps(rec),flush=True)
    report['common']['alphas']=ALPHAS
    report['common'].pop('same_initial_state_for_all_rules',None)
    report['common'].pop('same_alpha_for_all_rules',None)
    report['common']['same_delta_gate_and_initial_state']=True
    report['alpha_comparison']=cases
    np.savez_compressed(ROOT/'data/alpha_comparison.npz',**data)
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2))
    print('All three mixing fractions verified.',flush=True)
if __name__=='__main__':main()
