
import os, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- fungsi depth IDENTIK dengan script paper ----
def calculate_depth(circuit_ops, num_qubits):
    depths = [0] * num_qubits
    for op in circuit_ops:
        if op[0] == 1:
            depths[op[1]] += 1
        elif op[0] == 2:
            max_d = max(depths[op[1]], depths[op[2]]) + 1
            depths[op[1]] = depths[op[2]] = max_d
    return max(depths) if depths else 0

def load_data(metric_type):
    base_dir, qubits, rows = "GeneratedCircuits", [4, 5, 6], []
    if metric_type == 'Q1':
        folder_name, file_name = "Graph_Entanglement", "list_ent.pkl"
    else:
        folder_name, file_name = "Graph_Scott%s" % metric_type, "list_scott%s.pkl" % metric_type
    for q in qubits:
        folder = os.path.join(base_dir, "qubit-%d" % q, folder_name)
        cpath = os.path.join(folder, "list_circuit.pkl")
        vpath = os.path.join(folder, file_name)
        if not (os.path.exists(cpath) and os.path.exists(vpath)):
            print("  [skip] tidak ada: %s" % folder); continue
        with open(cpath, "rb") as f: circuits = pickle.load(f)
        with open(vpath, "rb") as f: vals = pickle.load(f)
        for i, circ in enumerate(circuits):
            rows.append({
                "Qubit": q,
                "Total_Gates": len(circ),
                "Depth": calculate_depth(circ, q),
                "U3_Gates": sum(1 for op in circ if op[0] == 1),
                "CZ_Gates": sum(1 for op in circ if op[0] == 2),
                "Metric_Value": float(vals[i][2]),
            })
    return pd.DataFrame(rows)

def ols(df, yname, xcols):
    cols = [np.ones(len(df))]
    for c in xcols: cols.append(df[c].values.astype(float))
    X = np.column_stack(cols); y = df[yname].values.astype(float)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X.dot(beta); dof = len(df) - X.shape[1]
    s2 = resid.dot(resid)/dof; cov = s2*np.linalg.inv(X.T.dot(X))
    se = np.sqrt(np.diag(cov)); t = beta/se
    return dict((n,(float(b),float(tt))) for n,b,tt in zip(["const"]+list(xcols), beta, t))

def analyze(metric_label, metric_id):
    print("\n" + "="*64)
    print("METRIK %s  (sumber: %s)" % (metric_label, "list_ent" if metric_id=="Q1" else "list_scott"+metric_id))
    print("="*64)
    df = load_data(metric_id)
    if df.empty:
        print("  data kosong"); return None
    df["U3_ratio"] = df["U3_Gates"]/df["Total_Gates"]
    print("  n=%d | depth %d..%d | gate %d..%d" % (
        len(df), df["Depth"].min(), df["Depth"].max(),
        df["Total_Gates"].min(), df["Total_Gates"].max()))

    # tren per depth (6-qubit, seperti panel utama)
    for q in [6]:
        sub = df[df["Qubit"]==q]
        g = sub.groupby("Depth")
        summ = pd.DataFrame({
            "n": g.size(), "Q_mean": g["Metric_Value"].mean(),
            "Q_std": g["Metric_Value"].std(), "U3ratio": g["U3_ratio"].mean(),
            "gates": g["Total_Gates"].mean()}).reset_index()
        print("\n  -- %d-qubit: Q vs depth --" % q)
        print(summ.to_string(index=False))
        # cek penurunan: bandingkan puncak vs depth tertinggi
        peak = summ.loc[summ["Q_mean"].idxmax()]
        last = summ.iloc[-1]
        print("  puncak Q=%.3f di depth %d ; depth tertinggi %d Q=%.3f ; selisih=%.3f" % (
            peak["Q_mean"], peak["Depth"], last["Depth"], last["Q_mean"],
            peak["Q_mean"]-last["Q_mean"]))

    # korelasi & regresi (semua qubit digabung)
    print("\n  [KORELASI]")
    for a,b in [("Depth","Metric_Value"),("U3_ratio","Metric_Value"),
                ("Depth","U3_ratio"),("Total_Gates","Metric_Value")]:
        r = np.corrcoef(df[a], df[b])[0,1]
        print("    corr(%-12s,%-12s)=%+0.3f" % (a,b,r))
    print("  [REGRESI TERKONTROL]")
    b1,t1 = ols(df,"Metric_Value",["Depth"])["Depth"]
    r = ols(df,"Metric_Value",["Depth","U3_ratio","Total_Gates"])
    b2,t2 = r["Depth"]
    print("    Depth sendiri        : b=%+0.4f t=%+0.1f" % (b1,t1))
    print("    Depth | U3ratio+gates : b=%+0.4f t=%+0.1f" % (b2,t2))
    if b2 < 0 and abs(t2) > 2:
        print("    -> efek depth tetap NEGATIF setelah kontrol = penurunan FISIKA NYATA")
    elif b2 > 0:
        print("    -> efek depth jadi POSITIF setelah kontrol = penurunan = ARTEFAK komposisi")
    else:
        print("    -> efek depth ~0 = depth bukan pengontrol utama")
    return df

def main():
    dfs = {}
    for label, mid in [("Q1","Q1"), ("Q2","2")]:
        d = analyze(label, mid)
        if d is not None: dfs[label] = d

    # plot Q vs depth utk 4,5,6 (reproduksi kolom tengah Fig 9) + panel sampel
    if "Q1" in dfs:
        df = dfs["Q1"]; colors={4:'#0C4B8E',5:'#E14D2A',6:'#008B74'}
        fig, ax = plt.subplots(1,2,figsize=(13,5))
        for q in [4,5,6]:
            s = df[df["Qubit"]==q].groupby("Depth")["Metric_Value"].agg(["mean","std","count"]).reset_index()
            ax[0].plot(s["Depth"], s["mean"], color=colors[q], lw=2, label="%d qubit"%q)
            ax[0].fill_between(s["Depth"], s["mean"]-s["std"].fillna(0), s["mean"]+s["std"].fillna(0), color=colors[q], alpha=.2)
            ax[1].plot(s["Depth"], s["count"], color=colors[q], lw=2, label="%d qubit"%q)
        ax[0].set_title("Q1 vs circuit depth (reproduksi Fig 9)"); ax[0].set_xlabel("depth"); ax[0].set_ylabel("Q1"); ax[0].legend(); ax[0].set_ylim(0,.7)
        ax[1].set_title("jumlah sampel per depth"); ax[1].set_xlabel("depth"); ax[1].set_ylabel("n"); ax[1].legend()
        plt.tight_layout(); plt.savefig("figure9_correct_diagnostic.png", dpi=130)
        print("\n seleai")

if __name__ == "__main__":
    main()