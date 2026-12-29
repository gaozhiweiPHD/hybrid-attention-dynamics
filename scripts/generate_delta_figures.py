#!/usr/bin/env python3
"""Reproduce the gated-delta figures and numerical audit from the actual recurrence.
Run from any directory: python3 scripts/generate_delta_figures.py
Dependencies: numpy, scipy, matplotlib. No external data or TeX installation needed.
"""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/hybrid-delta-matplotlib')
import json
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar, root
from scipy.linalg import null_space
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection

ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'figures'; DATA=ROOT/'data'
FIG.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':10,'mathtext.fontset':'cm',
    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
    'savefig.bbox':'tight','axes.labelsize':11})
U=np.array([1.,0.,0.]); R=.7; ALPHA=.405
BLUE='#176c91'; ORANGE='#c55e30'; PURPLE='#73529b'; RED='#b63e4c'; GRAY='#a8b1ba'

def delta(x): return .5-.3*np.tanh(2*np.asarray(x)[...,1])
def gamma(x): return .8*(1-delta(x))
def omega(s): return 2/(np.exp(1-s)+2)
def Z(x,a):
    x=np.asarray(x); return a*R*gamma(x)*x[...,0]+(1-a)*omega(x[...,0])
def normal(x,a):
    x=np.asarray(x); s=x[...,0]; y=x[...,1]; w=omega(s)
    dg=.48/np.cosh(2*y)**2
    return a*R*(gamma(x)*(1-s*s)-s*s*y*dg)+(1-a)*(1-s*s)*w*(1-w)
def q(t,p=0.):
    t,p=np.broadcast_arrays(t,p)
    return np.stack([np.cos(t),np.sin(t)*np.cos(p),np.sin(t)*np.sin(p)],axis=-1)
def full_field(X,a):
    """Memory recomputed along the sequence at every RHS evaluation, as in (2.2)."""
    X=np.asarray(X); d=X.shape[1]; M=np.zeros((d,d)); F=[]
    for i,x in enumerate(X):
        gate=.5-.3*np.tanh(2*x[1]); A=.8*(np.eye(d)-gate*np.outer(x,x))
        M=A@M+gate*np.outer(x,x)
        logits=X[:i+1]@x; weights=np.exp(logits-logits.max()); weights/=weights.sum()
        v=a*(M.T@x)+(1-a)*(weights@X[:i+1])
        F.append(v-x*np.dot(x,v))
    return np.array(F)
def circle_field(t,a): return -np.sin(t)*Z(q(t),a)
def alpha_branch(t):
    x=q(t); w=omega(x[...,0]); return w/(w-R*gamma(x)*x[...,0])
def dalpha(t):
    # alpha'=0 at the fold; use analytic partial_theta Z with alpha fixed.
    x=q(t); a=alpha_branch(t); c=np.cos(t); st=np.sin(t)
    dm=R*(.48*c*c/np.cosh(2*st)**2-gamma(x)*st)
    return -(a*dm-(1-a)*omega(c)*(1-omega(c))*st)/(R*gamma(x)*c-omega(c))
TF=brentq(dalpha,2.5,3.0,xtol=5e-15)
AF=float(alpha_branch(TF)); AC=float(alpha_branch(np.pi))
minimum=minimize_scalar(alpha_branch,bounds=(np.pi/2+1e-5,np.pi),method='bounded',options={'xatol':1e-14})
assert minimum.success and abs(minimum.fun-AF)<1e-12 and abs(minimum.x-TF)<1e-6
# Independent coupled solve of Z=0 and d_theta Z=0.
def fold_system(y):
    t,a=y; c=np.cos(t); st=np.sin(t); x=q(t)
    return [Z(x,a),a*R*(.48*c*c/np.cosh(2*st)**2-gamma(x)*st)-(1-a)*omega(c)*(1-omega(c))*st]
check=root(fold_system,[2.82,.385],tol=1e-11)
assert check.success and np.max(np.abs(fold_system(check.x)))<1e-12
assert np.max(np.abs(check.x-[TF,AF]))<1e-10
TB=brentq(lambda t:alpha_branch(t)-ALPHA,np.pi/2+1e-6,TF,xtol=1e-14)
TA=brentq(lambda t:alpha_branch(t)-ALPHA,TF,np.pi,xtol=1e-14)
A=q(TA); B=q(TB)

# Exact scalar elimination of the actual delta-rule equilibrium equation.
# With x=(s,y,z), Z=0 fixes gamma, then y; z=+/-sqrt(1-s^2-y^2).
# This parameterization resolves the entire closed curve, including both arcs.
smin,smax=A[0],B[0]
def curve_point(t):
    s=(smin+smax)/2-(smax-smin)/2*np.cos(t)
    required=-(1-ALPHA)*omega(s)/(ALPHA*R*s)
    y=.5*np.arctanh((required-.4)/.24)
    rad=1-s*s-y*y
    assert np.min(rad)>-1e-12
    z=np.sign(np.sin(t))*np.sqrt(np.maximum(0,rad))
    return np.stack([s,y,z],axis=-1)
curve_t=np.linspace(0,2*np.pi,2401)
curve=curve_point(curve_t); lam=normal(curve,ALPHA)
np.savetxt(DATA/'delta_sphere_curve.csv',np.column_stack([curve_t,curve,lam,Z(curve,ALPHA)]),delimiter=',',header='parameter,x1,x2,x3,Lambda,Z',comments='')
curve_res=max(np.linalg.norm(full_field(np.array([U,U,x]),ALPHA),axis=1).max() for x in curve[::8])

# True ODE trajectories on invariant meridians. We integrate the exact angular
# equation and independently check endpoints/RHS against the full matrix recurrence.
trajectories=[]; trajectory_audit=[]
for j,phi in enumerate([-.8,-.4,0.,.4,.8]):
    grid=np.linspace(np.pi/2+.001,np.pi-.000001,1000)
    f=lambda t:float(Z(q(t,phi),ALPHA))
    roots=[brentq(f,l,h,xtol=1e-14) for l,h in zip(grid[:-1],grid[1:]) if f(l)*f(h)<0]
    assert len(roots)==2
    unstable,stable=roots
    t0=unstable+.16*(stable-unstable)
    end=q(stable,phi)
    rhs=lambda t,th: -np.sin(th)*Z(q(th,phi),ALPHA)
    times=np.unique(np.r_[np.linspace(0,120,200),np.geomspace(120.1,2400,260)])
    sol=solve_ivp(rhs,[0,2400],[t0],method='DOP853',t_eval=times,rtol=2e-12,atol=2e-14)
    assert sol.success
    xyz=q(sol.y[0],phi); trajectories.append((xyz,end))
    np.savetxt(DATA/f'delta_sphere_trajectory_{j+1}.csv',np.column_stack([sol.t,xyz]),delimiter=',',header='time,x1,x2,x3',comments='')
    # Independent Cartesian integration of the full recurrence readout.
    def rhs_cart(t,x):
        x=x/np.linalg.norm(x)
        return full_field(np.array([U,U,x]),ALPHA)[2]
    cart=solve_ivp(rhs_cart,[0,2400],xyz[0],method='DOP853',rtol=2e-11,atol=2e-13)
    err=float(np.linalg.norm(xyz[-1]-end)); cart_err=float(np.linalg.norm(cart.y[:,-1]/np.linalg.norm(cart.y[:,-1])-end))
    assert err<1e-8 and cart_err<1e-8
    trajectory_audit.append({'phi':phi,'initial_theta':t0,'limit_theta':stable,'Lambda':float(normal(end,ALPHA)),
        'initial_distance':float(np.linalg.norm(xyz[0]-end)),'endpoint_error':err,'cartesian_error':cart_err})

# Main sphere (large panel) with a smaller local projection to resolve the arcs.
fig=plt.figure(figsize=(10.0,4.9))
ax=fig.add_axes([-.025,.075,.69,.88],projection='3d',computed_zorder=False)
# Thin wire sphere; no prescribed or stylized equilibrium geometry.
for s in [-.75,-.5,0,.5,.75]:
    ph=np.linspace(0,2*np.pi,240); rr=np.sqrt(1-s*s)
    ax.plot(np.full_like(ph,s),rr*np.cos(ph),rr*np.sin(ph),color='#d4dbe1',lw=.55,zorder=1)
for ph in np.linspace(0,np.pi,8,endpoint=False):
    pts=q(np.linspace(0,2*np.pi,360),ph)
    ax.plot(*pts.T,color='#d4dbe1',lw=.55,zorder=1)
pts=q(np.linspace(0,2*np.pi,360)); ax.plot(*pts.T,color='#a2adb7',lw=.9,ls=':',zorder=2)
for stable,col,style in [(True,BLUE,'solid'),(False,ORANGE,'dashed')]:
    visible=np.where(((lam<0)==stable)[:,None],curve,np.nan)
    ax.plot(*visible.T,color=col,lw=2.4,ls=style,zorder=5)
cols=plt.cm.Purples(np.linspace(.48,.88,len(trajectories)))
for (xyz,end),col in zip(trajectories,cols):
    ax.plot(*xyz.T,color=col,lw=1.4,zorder=6)
    ax.scatter(*xyz[0],s=25,facecolor='white',edgecolor=col,linewidth=1.1,zorder=8)
    ax.scatter(*end,s=19,color=col,zorder=9)
for pt,label,col in [(U,r'$u$', '#333333'),(-U,r'$-u$', '#333333'),(A,'A',BLUE),(B,'B',ORANGE)]:
    ax.scatter(*pt,s=23,color=col,zorder=10)
    shift=np.array([-.03,.03,.04]) if label in ['A','B'] else np.array([0,0,.08])
    ax.text(*(pt+shift),label,color=col,fontsize=11,zorder=11)
ax.set(xlim=(-1.05,1.05),ylim=(-1.05,1.05),zlim=(-1.05,1.05))
ax.set_box_aspect((1,1,1),zoom=1.28);ax.view_init(elev=23,azim=151); ax.set_axis_off()
ax.set_title(r'(a) Gated delta: $n=d=k=3$, $\alpha=0.405$',pad=-2,fontsize=11)
bx=fig.add_axes([.69,.24,.29,.55])
for stable,col,style in [(True,BLUE,'solid'),(False,ORANGE,'dashed')]:
    visible=np.where(((lam<0)==stable)[:,None],curve,np.nan)
    bx.plot(visible[:,1],visible[:,2],color=col,lw=2,ls=style,zorder=3)
for (xyz,end),col in zip(trajectories,cols):
    bx.plot(xyz[:,1],xyz[:,2],color=col,lw=1.3)
    bx.scatter(*xyz[0,1:],s=25,facecolor='white',edgecolor=col,zorder=6)
    bx.scatter(*end[1:],s=18,color=col,zorder=7)
for pt,label,col in [(A,'A',BLUE),(B,'B',ORANGE)]:
    bx.scatter(*pt[1:],s=28,color=col,zorder=8)
    bx.annotate(label,pt[1:],xytext=(-12,8) if label=='A' else (7,7),textcoords='offset points',color=col)
bx.axhline(0,color='#aaa',lw=.7,ls=':',zorder=0)
bx.set(xlim=(.035,.58),ylim=(-.30,.30),xlabel=r'$x_3\cdot e_2$',ylabel=r'$x_3\cdot e_3$')
bx.set_aspect('equal');bx.set_title('(b) Local projection',fontsize=11)
legend=[Line2D([0],[0],color=BLUE,lw=2,label=r'Attracting: $\Lambda<0$'),Line2D([0],[0],color=ORANGE,lw=2,ls='--',label=r'Repelling: $\Lambda>0$'),Line2D([0],[0],color=PURPLE,lw=1.4,label='ODE trajectories'),Line2D([0],[0],marker='o',color=PURPLE,mfc='white',lw=0,label='Initial'),Line2D([0],[0],marker='o',color=PURPLE,lw=0,label='Limit')]
fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.015),ncol=5,frameon=False,fontsize=9)
fig.savefig(FIG/'delta_equilibrium_sphere.pdf');fig.savefig(FIG/'delta_equilibrium_sphere.png',dpi=160);plt.close(fig)

# Phase portrait and basins of the same three-token system on the e1,e2 circle.
# Exact 1D basin boundaries: solve all equilibria and use the sign of the
# angular field between consecutive zeros; no finite-time convergence labels.
alphas=np.unique(np.r_[np.linspace(.35,.48,501),AF,AC,ALPHA,AF+np.geomspace(1e-10,.003,80)])
lower=np.full_like(alphas,np.nan);upper=np.full_like(alphas,np.nan);stable_branch=np.full_like(alphas,np.nan)
for j,a in enumerate(alphas):
    if a>=AF:
        lower[j]=brentq(lambda t:alpha_branch(t)-a,np.pi/2+1e-8,TF)
        if a<AC:
            stable_branch[j]=brentq(lambda t:alpha_branch(t)-a,TF,np.pi)
            upper[j]=np.pi
        else:
            upper[j]=brentq(lambda t:alpha_branch(t)-a,np.pi,1.5*np.pi-1e-8)
np.savetxt(DATA/'delta_phase_boundaries.csv',np.column_stack([alphas,lower,stable_branch,upper]),delimiter=',',header='alpha,lower_unstable_theta,stable_noncollinear_theta,upper_basin_boundary_theta',comments='')
thetas=np.linspace(np.pi/2+1e-6,1.5*np.pi-1e-6,3001);branch_a=alpha_branch(thetas)
branch_lam=normal(q(thetas),branch_a)
np.savetxt(DATA/'delta_phase_branch.csv',np.column_stack([thetas,branch_a,branch_lam]),delimiter=',',header='theta,alpha,Lambda',comments='')
initial=np.linspace(0,2*np.pi,801)
labels=np.zeros((len(initial),len(alphas)),dtype=np.int8)
for j,a in enumerate(alphas):
    if a>=AF:
        mask=(initial>lower[j])&(initial<upper[j]); labels[mask,j]=1 if a<AC else 2
        boundary=np.isclose(initial,lower[j],atol=1e-12,rtol=0)|np.isclose(initial,upper[j],atol=1e-12,rtol=0)
        labels[boundary,j]=3
    labels[np.isclose(initial,np.pi,atol=1e-12,rtol=0),j]=2 if a>=AC else 3
np.savez_compressed(DATA/'delta_circle_basins.npz',alpha=alphas,theta0=initial,attractor=labels,legend=np.array(['aligned','noncollinear','antipodal','stationary separatrix']))
# Independent integration at samples in each basin, away from separatrices.
basin_checks=[]
for a in [.36,.39,.405,.425,.445,.47]:
    if a>AF:
        lo=brentq(lambda t:alpha_branch(t)-a,np.pi/2+1e-8,TF)
        hi=np.pi if a<AC else brentq(lambda t:alpha_branch(t)-a,np.pi,1.5*np.pi-1e-8)
        target=brentq(lambda t:alpha_branch(t)-a,TF,np.pi) if a<AC else np.pi
        probes=[(lo-.15,0.),((lo+hi)/2,target),(hi+.15,2*np.pi)]
    else:probes=[(2.7,0.),(3.5,2*np.pi)]
    for t0,target in probes:
        sol=solve_ivp(lambda t,y:circle_field(y,a),[0,10000],[t0],method='DOP853',rtol=1e-10,atol=1e-12)
        error=abs(np.angle(np.exp(1j*(sol.y[0,-1]-target))))
        assert error<1e-7
        basin_checks.append({'alpha':a,'theta0':t0,'target':float(target),'error':float(error)})

fig=plt.figure(figsize=(10,4.6));gs=fig.add_gridspec(2,2,height_ratios=[5,1],hspace=.1,wspace=.29)
ax=fig.add_subplot(gs[0,0]);small=fig.add_subplot(gs[1,0],sharex=ax);bx=fig.add_subplot(gs[:,1])
for mask,col,ls in [(branch_lam<0,BLUE,'-'),(branch_lam>0,ORANGE,'--')]:
    vals=np.where(mask,thetas/np.pi,np.nan)
    ax.plot(branch_a,vals,color=col,ls=ls,lw=1.9)
ax.plot([.35,AC],[1,1],color=RED,ls='--',lw=1.6);ax.plot([AC,.48],[1,1],color=RED,lw=1.9)
small.plot([.35,.48],[0,0],color='#4d7994',lw=2)
ax.scatter([AF,AC],[TF/np.pi,1],s=25,c='#333',zorder=8)
ax.scatter([ALPHA,ALPHA],[TA/np.pi,TB/np.pi],c=[BLUE,ORANGE],s=28,zorder=9)
ax.annotate('A',(ALPHA,TA/np.pi),xytext=(7,1),textcoords='offset points',color=BLUE)
ax.annotate('B',(ALPHA,TB/np.pi),xytext=(7,-10),textcoords='offset points',color=ORANGE)
ax.set(ylim=(.73,1.13),ylabel=r'Equilibrium angle $\theta_*/\pi$');ax.tick_params(labelbottom=False)
small.set(ylim=(-.035,.035),yticks=[0],xlabel=r'Mixing fraction $\alpha$');small.set_ylabel(r'$\theta_*/\pi$')
small.text(.353,.014,r'Complete alignment: $x_3=u$',fontsize=9)
ax.spines['bottom'].set_visible(False);small.spines['top'].set_visible(False)
for side in [0,1]:
    ax.plot([side-.012,side+.012],[-.015,.015],transform=ax.transAxes,color='#555',clip_on=False,lw=.8)
    small.plot([side-.012,side+.012],[.96,1.04],transform=small.transAxes,color='#555',clip_on=False,lw=.8)
# Vector fills make an exact basin diagram rather than a raster heatmap.
bx.set_facecolor('#dce9ef')
mask=(alphas>=AF)&(alphas<=AC);bx.fill_between(alphas,lower/np.pi,upper/np.pi,where=mask,color='#a9d2c5',interpolate=True)
mask=alphas>=AC;bx.fill_between(alphas,lower/np.pi,upper/np.pi,where=mask,color='#edc4c6',interpolate=True)
bx.plot(alphas,lower/np.pi,color=ORANGE,ls='--',lw=1);bx.plot(alphas,upper/np.pi,color=ORANGE,ls='--',lw=1)
bx.set(ylim=(.73,1.13),ylabel=r'Initial angle $\theta_0/\pi$',xlabel=r'Mixing fraction $\alpha$')
bx.text(.358,1.06,r'$u$',color='#4d7994',fontsize=12)
bx.text(.409,.92,'Noncollinear',fontsize=9,ha='center',rotation=0,color='#225f50')
bx.text(.457,.98,r'$-u$',fontsize=12,color=RED,ha='center')
bx.text(.37,.775,r'$u$',color='#4d7994',fontsize=12)
for axis in [ax,bx]:
    axis.set_xlim(.35,.48)
    for val,label,sty,col in [(AF,r'$\alpha_f$',':','#666'),(ALPHA,r'$0.405$','-.',PURPLE),(AC,r'$\alpha_c$',':','#666')]:
        axis.axvline(val,color=col,ls=sty,lw=.85,zorder=0)
        axis.text(val,1.015,label,transform=axis.get_xaxis_transform(),ha='center',va='bottom',fontsize=10,color=col)
    axis.set_xticks([.36,.40,.44,.48]);axis.grid(axis='y',alpha=.15,lw=.5)
ax.set_title('(a) Equilibria and stability',y=1.14,fontsize=11)
bx.set_title(r'(b) Basins on $\mathrm{span}\{e_1,e_2\}\cap\mathbb{S}^2$',y=1.10,fontsize=11)
fig.legend(handles=[Line2D([0],[0],color='#444',lw=1.8,label='Attracting'),Line2D([0],[0],color='#444',ls='--',lw=1.8,label='Unstable')],loc='lower center',bbox_to_anchor=(.5,-.07),ncol=2,frameon=False)
fig.savefig(FIG/'delta_phase_transition.pdf');fig.savefig(FIG/'delta_phase_transition.png',dpi=160);plt.close(fig)

# Critical scaling for n=k=3 (no two-token threshold is mixed into these data).
c=omega(-1)+.28;g=.336
scaling=[]
for eps in [1e-2,3e-3,1e-3,3e-4,1e-4]:
    a=AC-eps;t=brentq(lambda t:alpha_branch(t)-a,TF,np.pi,xtol=5e-15)
    x=q(t);sig=np.linalg.svd(np.array([U,U,x]),compute_uv=False)[1]
    scaling.append([eps,np.pi-t,-normal(x,a),sig,-normal(x,a)/eps,sig/eps])
np.savetxt(DATA/'delta_critical_scaling.csv',scaling,delimiter=',',header='epsilon,angular_distance,normal_decay,sigma2,normal_decay_over_epsilon,sigma2_over_epsilon',comments='')

# Verify the retained five-token experiment using the same matrix recurrence.
X0=np.array([U,q(.9,1.5),q(np.pi-.45,0),q(1.8,-1.1),q(2.2,1.5)])
five=[]
for a,T in [(0.,300.),(.405,6000.),(1.,300.)]:
    sol=solve_ivp(lambda t,y:full_field(y.reshape(5,3),a).ravel(),[0,T],X0.ravel(),method='LSODA',rtol=3e-11,atol=3e-13,dense_output=True)
    assert sol.success
    limit=sol.y[:,-1].reshape(5,3)
    sample=np.unique(np.r_[np.linspace(0,min(T,100),500),np.geomspace(100.01,T,500)])
    values=sol.sol(sample).T.reshape(-1,5,3)
    np.savez_compressed(DATA/f'delta_five_token_alpha_{a:g}.npz',time=sample,X=values,limit=limit)
    sv=np.linalg.svd(limit,compute_uv=False)
    diagonal_spectra=[]
    for i in range(1,5):
        basis=null_space(limit[i][None,:]); cols=[]
        for v in basis.T:
            plus=limit.copy();minus=limit.copy();step=1e-6
            plus[i]+=step*v;minus[i]-=step*v
            plus[i]/=np.linalg.norm(plus[i]);minus[i]/=np.linalg.norm(minus[i])
            cols.append(basis.T@(full_field(plus,a)[i]-full_field(minus,a)[i])/(2*step))
        diagonal_spectra.append(np.linalg.eigvals(np.column_stack(cols)).real.tolist())
    if a==.405:
        assert max(diagonal_spectra[0])<0 and min(diagonal_spectra[1])<0
        assert abs(max(diagonal_spectra[1]))<1e-7
        assert max(diagonal_spectra[2]+diagonal_spectra[3])<0
    five.append({'diagonal_spectra':diagonal_spectra,'alpha':a,'T':T,'singular_values':sv.tolist(),'max_residual':float(np.linalg.norm(full_field(limit,a),axis=1).max()),'max_norm_error':float(np.abs(np.linalg.norm(limit,axis=1)-1).max())})

# Spot checks of the reduced expression and its directional derivative against
# the independent full matrix recurrence and a centered spherical difference.
rng=np.random.default_rng(2941);reduction_error=0.;normal_error=0.
for j in range(100):
    x=rng.normal(size=3);x/=np.linalg.norm(x);a=rng.uniform()
    v=U-x[0]*x
    reduction_error=max(reduction_error,np.linalg.norm(full_field(np.array([U,U,x]),a)[2]-Z(x,a)*v))
    h=2e-6;xp=x+h*v;xm=x-h*v;xp/=np.linalg.norm(xp);xm/=np.linalg.norm(xm)
    normal_error=max(normal_error,abs((Z(xp,a)-Z(xm,a))/(2*h)-normal(x,a)))
assert reduction_error<1e-12 and normal_error<1e-8 and curve_res<1e-12
report={'parameters':{'n':3,'d':3,'k':3,'beta':1.,'rho':.8,'delta':'0.5 - 0.3 tanh(2 x[1])','R':R,'alpha_slice':ALPHA},
'alpha_fold':AF,'fold_minimization':[float(minimum.x),float(minimum.fun)],'theta_fold':TF,'alpha_c':AC,'independent_fold_solution':check.x.tolist(),
'intersection_A':{'theta':TA,'point':A.tolist(),'Lambda':float(normal(A,ALPHA))},
'intersection_B':{'theta':TB,'point':B.tolist(),'Lambda':float(normal(B,ALPHA))},
'curve_max_full_residual':float(curve_res),'curve_Lambda_range':[float(lam.min()),float(lam.max())],
'reduction_error':float(reduction_error),'normal_finite_difference_error':float(normal_error),
'sphere_trajectories':trajectory_audit,'basin_integration_checks':basin_checks,
'critical_limits':{'normal_decay_over_epsilon':float(c),'sigma2_over_epsilon':float(np.sqrt(2/3)*c/(AC*g))},
'five_token_verification':five,'versions':{'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__}}
(DATA/'numerical_validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

