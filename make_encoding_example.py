
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib import gridspec

plt.rcParams.update({'font.size':10,'figure.facecolor':'white'})
DARK="#2C3E50"; GRAY="#95A5A6"

def draw_circuit(ax, u3, cz, title, note, notecolor=DARK):
    """u3: list of (x, qubit); cz: list of (x, qa, qb)"""
    for q in range(4):
        ax.plot([0.2,6.4],[3-q,3-q],'k-',lw=1)
        ax.text(-0.05,3-q,f"$q_{q}$",ha='right',va='center',fontsize=10)
    for x,q in u3:
        ax.add_patch(FancyBboxPatch((x-0.3,3-q-0.25),0.6,0.5,boxstyle="round,pad=0.02",
                                    fc="#F5CBA7",ec="k",lw=0.9))
        ax.text(x,3-q,"U3",ha='center',va='center',fontsize=8,fontweight='bold')
    for x,a,b in cz:
        ax.plot([x,x],[3-a,3-b],'k-',lw=1.5)
        ax.plot(x,3-a,'ko',ms=6); ax.plot(x,3-b,'ko',ms=6)
    ax.set_xlim(-0.6,6.6); ax.set_ylim(-1.15,3.6); ax.axis('off')
    ax.set_title(title,fontsize=10.5,fontweight='bold',loc='left')
    ax.text(3.0,-0.85,note,ha='center',fontsize=8.6,style='italic',color=notecolor)

def draw_X(ax, X, hl=None):
    for i in range(4):
        for j in range(6):
            bg = "#FDEBD0" if j<2 else "#EBF5FB"
            ax.add_patch(plt.Rectangle((j-0.5,i-0.5),1,1,fc=bg,ec='gray',lw=0.5))
            ax.text(j,i,str(X[i,j]),ha='center',va='center',fontsize=10,
                    fontweight='bold' if j<2 else 'normal')
    ax.set_xticks(range(6)); ax.set_xticklabels(["#U3","deg","$e_0$","$e_1$","$e_2$","$e_3$"],fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels([f"$q_{i}$" for i in range(4)],fontsize=9)
    ax.set_xlim(-0.5,5.5); ax.set_ylim(3.5,-0.5); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title("$X$",fontsize=10,loc='left')

def draw_A(ax, A):
    ax.imshow(A,cmap='Oranges',vmin=0,vmax=2.5)
    for i in range(4):
        for j in range(4):
            ax.text(j,i,str(A[i,j]),ha='center',va='center',fontsize=11,
                    color='white' if A[i,j]>=2 else 'black',fontweight='bold')
    ax.set_xticks(range(4)); ax.set_xticklabels([f"$q_{i}$" for i in range(4)],fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels([f"$q_{i}$" for i in range(4)],fontsize=8)
    ax.tick_params(length=0); ax.set_title("$A$",fontsize=10,loc='left')

fig = plt.figure(figsize=(15.5,15))
gs = gridspec.GridSpec(4,3,width_ratios=[1.7,1.15,0.85],hspace=0.5,wspace=0.3)


ax=plt.subplot(gs[0,0])
draw_circuit(ax,[(1,0),(1,1),(1,2),(1,3),(2.2,0)],[],
  "Example 1 — product circuit (no entangler)",
  "A = 0  ⇒  the state is separable for EVERY parameter draw: $Q_1=Q_2=0$ exactly.\nQIG reads this off immediately.")
X1=np.array([[2,0,1,0,0,0],[1,0,0,1,0,0],[1,0,0,0,1,0],[1,0,0,0,0,1]])
A1=np.zeros((4,4),dtype=int)
draw_X(plt.subplot(gs[0,1]),X1); draw_A(plt.subplot(gs[0,2]),A1)


ax=plt.subplot(gs[1,0])
draw_circuit(ax,[(1,0),(1,1),(1,2),(4,1)],[(2,0,1),(3,1,2),(5,0,1)],
  "Example 2 — interleaved U3/CZ, repeated bond (0,1)",
  "Weighted adjacency: bond (0,1) used twice ⇒ $A_{01}=2$; $q_3$ untouched (isolated node).")
X2=np.array([[1,2,1,0,0,0],[2,3,0,1,0,0],[1,1,0,0,1,0],[0,0,0,0,0,1]])
A2=np.array([[0,2,0,0],[2,0,1,0],[0,1,0,0],[0,0,0,0]])
draw_X(plt.subplot(gs[1,1]),X2); draw_A(plt.subplot(gs[1,2]),A2)


ax=plt.subplot(gs[2,0])
draw_circuit(ax,[(3,1)],[(1,0,1),(1.9,1,2),(2.8,2,3),(4,1,2),(4.9,0,1)],
  "Example 3 — entangler-dense chain",
  "High CZ multiplicity across all bonds ⇒ large degrees; hub structure at $q_1$ visible in $X$ and $A$.")
X3=np.array([[0,2,1,0,0,0],[1,4,0,1,0,0],[0,3,0,0,1,0],[0,1,0,0,0,1]])
A3=np.array([[0,2,0,0],[2,0,2,0],[0,2,0,1],[0,0,1,0]])
draw_X(plt.subplot(gs[2,1]),X3); draw_A(plt.subplot(gs[2,2]),A3)


ax=plt.subplot(gs[3,0])
draw_circuit(ax,[(3.2,0),(4,1),(4.8,1),(4,2)],[(1,0,1),(1.8,0,1),(2.6,1,2)],
  "Example 4 — SAME gate multiset as Ex. 2, all CZs first",
  "Identical $X$, $A$ as Example 2 — but CZ acts trivially on $|0\\rangle^{\\otimes n}$, so this circuit is a\nPRODUCT state ($Q\\approx0$)! Order matters; QIG alone cannot see it → the gate-DAG branch supplies it (fusion).",
  notecolor="#C0392B")
draw_X(plt.subplot(gs[3,1]),X2); draw_A(plt.subplot(gs[3,2]),A2)

fig.suptitle("Worked examples: circuit → QIG matrices $(X, A)$ — what the encoding captures, and what it deliberately discards",
             fontsize=13.5,fontweight='bold',y=0.995)
fig.savefig("fig_encoding_examples.png",dpi=300,bbox_inches='tight')
print("saved fig_encoding_examples.png")