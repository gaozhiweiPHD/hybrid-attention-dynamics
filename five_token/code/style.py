"""Shared scientific plotting style and orthographic sphere view."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
STYLE={'font.family':'DejaVu Serif','mathtext.fontset':'dejavuserif','font.size':12,
 'axes.titlesize':15,'axes.labelsize':12,'legend.fontsize':11,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,
 'xtick.direction':'out','ytick.direction':'out','xtick.major.size':3,
 'ytick.major.size':3,'grid.color':'#dfe3e6','grid.alpha':.65,
 'pdf.fonttype':42,'savefig.dpi':240,'figure.facecolor':'white'}
plt.rcParams.update(STYLE)
TOKEN_COLORS=['#1888b5','#009c7e','#9a66b0','#dc7b23']
az=np.deg2rad(28);el=np.deg2rad(45)
ROT=np.array([[-np.sin(az),np.cos(az),0],
              [-np.sin(el)*np.cos(az),-np.sin(el)*np.sin(az),np.cos(el)],
              [np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)]])
def project(X):return np.asarray(X)@ROT.T
def depth_line(ax,X,color,lw=1,back_alpha=.3,front_alpha=1,back_ls='--',front_ls='-',zorder=2):
    Q=project(X)
    for front,al,ls in [(False,back_alpha,back_ls),(True,front_alpha,front_ls)]:
        q=Q.copy();q[(q[:,2]>=0)!=front,:2]=np.nan
        ax.plot(q[:,0],q[:,1],color=color,lw=lw,ls=ls,alpha=al,zorder=zorder)

def sphere_grid(ax):
    ax.add_patch(Circle((0,0),1,facecolor='#f6f9fc',edgecolor='#b8cbdc',lw=.9,zorder=0))
    th=np.linspace(0,2*np.pi,1201)
    for phi in np.linspace(0,np.pi,9,endpoint=False):
        X=np.c_[np.sin(th)*np.cos(phi),np.sin(th)*np.sin(phi),np.cos(th)]
        depth_line(ax,X,'#b7cbdc',.62,.35,.73,back_ls=':',zorder=1)
    for lat in np.deg2rad([-60,-30,0,30,60]):
        X=np.c_[np.cos(lat)*np.cos(th),np.cos(lat)*np.sin(th),np.full_like(th,np.sin(lat))]
        depth_line(ax,X,'#b7cbdc',.62,.35,.73,back_ls=':',zorder=1)
    ax.set_aspect('equal');ax.set_xlim(-1.18,1.18);ax.set_ylim(-1.16,1.13);ax.axis('off')

