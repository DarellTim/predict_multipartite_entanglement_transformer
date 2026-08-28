
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

plt.rcParams.update({'font.size':11,'axes.grid':True,'grid.alpha':0.25,'grid.linestyle':'--',
                     'axes.axisbelow':True,'figure.facecolor':'white','axes.facecolor':'white'})
C_FUS="#C0392B"; C_GATE="#2C3E50"; C_QIG="#E67E22"; C_GG="#7F8C8D"; C_GB="#BDC3C7"

# ---------- REAL DATA (from verdict CSVs) ----------
# fusion & gate RMSE / rho across qubit 4..8, Q1 & Q2
q = ["4","5","6","7","8"]; qx=[4,5,6,7,8]
rmse = {
 ("q2","fusion"):[0.03915,0.04159,0.03957,0.03960,0.03886],
 ("q2","gate"):  [0.04986,0.05507,0.05316,0.05571,0.05387],
 ("q1","fusion"):[0.04396,0.04390,0.04016,0.03962,0.03850],
 ("q1","gate"):  [0.05743,0.05899,0.05451,0.05521,0.05327],
}
rho = {
 ("q2","fusion"):[0.9411,0.9405,0.9395,0.9384,0.9342],
 ("q2","gate"):  [0.9154,0.9081,0.9058,0.8849,0.8842],
 ("q1","fusion"):[0.9466,0.9437,0.9424,0.9410,0.9369],
 ("q1","gate"):  [0.9196,0.9099,0.9089,0.8916,0.8893],
}


fig = plt.figure(figsize=(12,8))
gs = gridspec.GridSpec(2,2,hspace=0.28,wspace=0.22)
panels=[("q1","rmse","(a) $Q_1$ — RMSE","RMSE (lower better)"),
        ("q2","rmse","(b) $Q_2$ — RMSE","RMSE (lower better)"),
        ("q1","rho","(c) $Q_1$ — Spearman $\\rho$","$\\rho$ (higher better)"),
        ("q2","rho","(d) $Q_2$ — Spearman $\\rho$","$\\rho$ (higher better)")]
for i,(m,metric,title,ylab) in enumerate(panels):
    ax=plt.subplot(gs[i//2,i%2])
    D = rmse if metric=="rmse" else rho
    ax.axvspan(3.7,6.3,color="#3498DB",alpha=0.05)
    ax.axvspan(6.3,8.3,color="#E67E22",alpha=0.06)
    ax.plot(qx,D[(m,"fusion")],'-o',color=C_FUS,lw=2.2,ms=7,label="Fusion (gate+QIG)",zorder=3)
    ax.plot(qx,D[(m,"gate")],'-s',color=C_GATE,lw=2.2,ms=6,label="Gate-only (baseline)",zorder=3)
    # annotate gap at 8
    y1,y2=D[(m,"fusion")][-1],D[(m,"gate")][-1]
    ax.annotate("",xy=(8,y1),xytext=(8,y2),arrowprops=dict(arrowstyle="<->",color="gray",lw=1))
    ax.text(8.12,(y1+y2)/2,f"Δ={abs(y2-y1):.3f}",fontsize=8,va="center",color="gray")
    ax.set_title(title,fontweight='bold',fontsize=12)
    ax.set_xlabel("Number of qubits"); ax.set_ylabel(ylab)
    ax.set_xticks(qx); ax.set_xlim(3.6,8.7)
    if i==0: ax.legend(fontsize=9,loc="upper right")
    if i==1:
        ax.text(5.0,0.0575,"4–6 + Mix\n(dim 10/41)",fontsize=7.5,ha="center",color="#2471A3",style="italic")
        ax.text(7.5,0.0575,"7–8 scalability\n(dim 12/51)",fontsize=7.5,ha="center",color="#B9770E",style="italic")
fig.suptitle("Scalability of the QIG surrogate across system size (4→8 qubits)",
             fontsize=14,fontweight='bold',y=0.98)
fig.savefig("fig_scalability.png",dpi=300,bbox_inches='tight'); plt.close()
print("fig_scalability.png done")


qc=["4","5","6","Mix"]; xc=np.arange(len(qc))
ctrl_rmse={
 "q2":{"gate":[0.04986,0.05507,0.05316,0.04799],"gate_gate":[0.05002,0.05514,0.05331,0.04760],
       "gate_big":[0.05101,0.05663,0.05496,0.04928],"qig":[0.04402,0.04501,0.04337,0.04299],
       "fusion":[0.03915,0.04159,0.03957,0.03676]},
 "q1":{"gate":[0.05743,0.05899,0.05451,0.05362],"gate_gate":[0.05901,0.05741,0.05442,0.05126],
       "gate_big":[0.05923,0.06055,0.05635,0.05537],"qig":[0.05077,0.04811,0.04458,0.04633],
       "fusion":[0.04396,0.04390,0.04016,0.03979]},
}
order=[("gate","Gate",C_GATE),("gate_gate","Gate+Gate",C_GG),("gate_big","Gate big (h=64)",C_GB),
       ("qig","QIG-only",C_QIG),("fusion","Fusion",C_FUS)]
fig,axes=plt.subplots(1,2,figsize=(13.5,5)); w=0.16
for ax,m,tt in zip(axes,["q1","q2"],["(a) $Q_1$","(b) $Q_2$"]):
    for j,(k,lab,col) in enumerate(order):
        ax.bar(xc+(j-2)*w,ctrl_rmse[m][k],w,label=lab,color=col,edgecolor='white',lw=0.5)
    ax.set_xticks(xc); ax.set_xticklabels([f"{c}q" if c!="Mix" else "Mix" for c in qc])
    ax.set_ylabel("RMSE (final epoch)"); ax.set_title(f"{tt} — capacity-controlled ablation",fontweight='bold',fontsize=12)
    ax.set_ylim(0.035,0.065); ax.grid(axis='x',alpha=0)
    if m=="q1": ax.legend(fontsize=8.5,ncol=1,loc="upper right")
fig.suptitle("QIG gain is information, not capacity:  gate ≈ gate+gate ≈ gate-big  >  QIG  >  Fusion",
             fontsize=13,fontweight='bold',y=1.00)
fig.tight_layout(); fig.savefig("fig_control_ablation.png",dpi=300,bbox_inches='tight'); plt.close()
print("fig_control_ablation.png done")

# ===== FIGURE 3: QAS UTILITY =====
qa=["4","5","6","7","8","Mix"]; xa=np.arange(len(qa))
recall={ # Q2
 "1%":[0.40,0.50,0.40,0.50,0.35,0.517],"5%":[0.61,0.55,0.58,0.60,0.65,0.667],
 "10%":[0.745,0.71,0.695,0.685,0.765,0.735],"20%":[0.825,0.815,0.79,0.7975,0.80,0.8317]}
enrich=[7.45,7.10,6.95,6.85,7.65,7.35]; spe=[5.37,5.59,5.49,5.57,5.66,6.01]
fig,axes=plt.subplots(1,2,figsize=(13.5,5))
# (a) recall@k grouped bars
ax=axes[0]; ks=list(recall.keys()); w=0.2; cols=["#D5D8DC","#AAB7B8","#E67E22","#C0392B"]
for j,k in enumerate(ks):
    ax.bar(xa+(j-1.5)*w,recall[k],w,label=f"Recall@{k}",color=cols[j],edgecolor='white',lw=0.5)
ax.set_xticks(xa); ax.set_xticklabels([f"{c}q" if c!="Mix" else "Mix" for c in qa])
ax.set_ylabel("Recall"); ax.set_ylim(0,1.0); ax.grid(axis='x',alpha=0)
ax.set_title("(a) Recall@k — surrogate top-k vs true top-k ($Q_2$)",fontweight='bold',fontsize=12)
ax.legend(fontsize=8.5,ncol=2,loc="upper center")
ax.axhline(0.1,ls=':',color='gray',lw=1); ax.text(5.3,0.12,"random @10%",fontsize=7,color='gray')
# (b) enrichment + sim speedup
ax=axes[1]; w=0.35
b1=ax.bar(xa-w/2,enrich,w,label="Enrichment @10%",color="#E67E22",edgecolor='white')
b2=ax.bar(xa+w/2,spe,w,label="Simulation speedup",color="#C0392B",edgecolor='white')
ax.set_xticks(xa); ax.set_xticklabels([f"{c}q" if c!="Mix" else "Mix" for c in qa])
ax.set_ylabel("Factor (×)"); ax.set_title("(b) QAS efficiency ($Q_2$)",fontweight='bold',fontsize=12)
ax.grid(axis='x',alpha=0); ax.axhline(1,ls=':',color='gray',lw=1)
for b in b1: ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.1,f"{b.get_height():.1f}",ha='center',fontsize=7.5)
for b in b2: ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.1,f"{b.get_height():.1f}",ha='center',fontsize=7.5)
ax.legend(fontsize=9,loc="upper center")
fig.suptitle("Surrogate utility for QAS pre-screening: ~7× enrichment, ~5.5× fewer simulations",
             fontsize=13,fontweight='bold',y=1.00)
fig.tight_layout(); fig.savefig("fig_qas_utility.png",dpi=300,bbox_inches='tight'); plt.close()
print("fig_qas_utility.png done")