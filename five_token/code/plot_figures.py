"""Original five-token trajectory and convergence figures accompanying the manuscript."""
import json
import numpy as np
import style as s
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch,Patch
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator
from model import ROOT

FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
D=np.load(ROOT/'data/alpha_comparison.npz')
R=json.loads((ROOT/'verification.json').read_text())
CASE_COLORS=['#315f8c','#159a81','#cd813a']

def save(fig,name):
    for ext in ['pdf','png']:fig.savefig(FIG/(name+'.'+ext),bbox_inches='tight',pad_inches=.09)
    plt.close(fig)
def grid(ax):
    ax.grid(which='major',lw=.65);ax.set_axisbelow(True)
def clipped(ax,t,y,**kwargs):
    ii=np.flatnonzero(y<1e-9);stop=int(ii[0]) if len(ii) else len(y)
    if stop>1:ax.semilogy(t[:stop],y[:stop],**kwargs)
    return float(t[max(0,stop-1)])

def spheres():
    fig,axs=plt.subplots(1,3,figsize=(13.6,4.3))
    fig.subplots_adjust(left=.015,right=.99,bottom=.18,top=.91,wspace=.04)
    for j,ax in enumerate(axs):
        s.sphere_grid(ax);Y=D[f'case{j}_X'];u=np.array([1.,0,0]);end=Y[-1]
        if j==1:
            v=end[2]-(end[2]@u)*u;v/=np.linalg.norm(v);a=np.linspace(0,2*np.pi,1201)
            plane=np.cos(a)[:,None]*u+np.sin(a)[:,None]*v
            s.depth_line(ax,plane,'#819bab',1.05,.35,.85,back_ls='--',front_ls='--',zorder=2)
        for i,col in enumerate(s.TOKEN_COLORS,1):
            Q=s.project(Y[:,i]);s.depth_line(ax,Y[:,i],col,2.1,.57,1,back_ls='-',zorder=4)
            ax.scatter(*Q[0,:2],s=40,facecolors='white',edgecolors=col,lw=1.4,zorder=7)
            ax.scatter(*Q[-1,:2],s=23,c=col,edgecolors='white',lw=.5,zorder=11-i)
            ds=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Q[:,:2],axis=0),axis=1))]
            if ds[-1]>.07:
                a=np.searchsorted(ds,.42*ds[-1]);b=min(np.searchsorted(ds,.54*ds[-1]),len(ds)-1)
                ax.add_patch(FancyArrowPatch(Q[a,:2],Q[b,:2],arrowstyle='-|>',mutation_scale=12,
                                            color=col,lw=1.6,zorder=6,shrinkA=0,shrinkB=0))
        q=s.project(u);ax.scatter(*q[:2],s=31,c='#344b58',edgecolors='white',lw=.4,zorder=12)
        ax.text(q[0]-.07,q[1]-.11,r'$u$',fontsize=14,ha='right',va='top')
        if j==2:
            q=s.project(-u);ax.scatter(*q[:2],s=31,c='#344b58',edgecolors='white',lw=.4,zorder=12)
            ax.text(q[0]-.02,q[1]+.08,r'$-u$',fontsize=13,ha='right',va='bottom')
        alpha=R['alpha_comparison'][j]['alpha']
        rank=['Rank-one limit','Rank-two limit','Rank-one limit'][j]
        ax.set_title(rf'({chr(97+j)}) $\alpha={alpha:g}$'+'\n'+rank,pad=8,fontsize=14)
    handles=[Line2D([],[],color=c,lw=2,label=rf'$x_{{{i}}}$') for i,c in enumerate(s.TOKEN_COLORS,2)]
    handles += [Line2D([],[],ls='',marker='o',mfc='white',mec='#72838c',label='Initial'),
                Line2D([],[],ls='',marker='o',color='#72838c',label='Numerical limit'),
                Line2D([],[],ls='--',color='#819bab',label='Limit plane in (b)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.015),ncol=7,frameon=False,
               handlelength=1.7,columnspacing=1.3,fontsize=10.5)
    save(fig,'01_delta_alpha_trajectories')

def convergence():
    fig,axs=plt.subplots(1,2,figsize=(11.8,4.3))
    fig.subplots_adjust(left=.075,right=.985,bottom=.27,top=.89,wspace=.30)
    ax=axs[0];t=D['case1_t']
    xmax=clipped(ax,t,D['case1_error'],color='#315f8c',lw=2.3,
                 label=r'$\max_i\|x_i(t)-x_{i,\infty}\|$')
    clipped(ax,t,D['case1_residual'],color='#cd813a',lw=2.1,ls='--',
            label=r'$\max_i\|F_i(X(t))\|$')
    ax.set(xlim=(0,np.ceil(xmax/500)*500),ylim=(1e-9,3),xlabel='Continuous depth $t$',ylabel='Error / residual')
    ax.legend(loc='upper right',frameon=False,fontsize=10)
    ax.set_title('Convergence to equilibrium',fontsize=13.5,pad=11)
    handles=[];xmax=0
    for j,c in enumerate(CASE_COLORS):
        t=D[f'case{j}_t'];sv=D[f'case{j}_sv']
        if j!=1:xmax=max(xmax,clipped(axs[1],t,sv[:,1],color=c,lw=2.2))
        else:axs[1].semilogy(t,sv[:,1],color=c,lw=2.2)
        handles.append(Line2D([],[],color=c,lw=2.2,label=rf'Case ({chr(97+j)}): $\sigma_2$'))
    xmax=max(xmax,clipped(axs[1],D['case1_t'],D['case1_sv'][:,2],color=CASE_COLORS[1],lw=2,ls='--'))
    handles.append(Line2D([],[],color=CASE_COLORS[1],lw=2,ls='--',label=r'Case (b): $\sigma_3$'))
    axs[1].set(xlim=(0,np.ceil(xmax/20)*20),ylim=(1e-9,3),xlabel='Continuous depth $t$',ylabel='Singular value')
    axs[1].set_title('Singular values in the three cases',fontsize=13.5,pad=11)
    for ax in axs:ax.set_yticks([1,1e-3,1e-6,1e-9]);grid(ax);ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.01),ncol=4,frameon=False,fontsize=10.5)
    save(fig,'02_delta_convergence_and_rank')


def main():
    spheres()
    convergence()
    print('Five-token figures exported.', flush=True)

if __name__=='__main__':
    main()
