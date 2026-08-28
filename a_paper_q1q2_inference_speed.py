

import os
import csv
import matplotlib.pyplot as plt

# --- CONFIGURATION PATHS ---
# Sesuaikan path ini dengan lokasi file CSV hasil run Anda sebelumnya
CSV_Q1_PATH = "a_results_q1/a_q1_inference_speed.csv"
CSV_Q2_PATH = "a_results_q2/a_q2_inference_speed.csv"
OUTPUT_DIR = "a_results_combined"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_benchmark_csv(file_path):
    """Membaca file CSV lama dan mengubah detik (_s) ke milidetik (ms)"""
    if not os.path.exists(file_path):
        print(f"❌ File tidak ditemukan: {file_path}")
        return None
    
    data = {'N': [], 't_trans_ms': [], 't_qis_ms': [], 'speedup': []}
    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data['N'].append(int(row['N']))
            # Konversi ke milidetik karena data asli dalam satuan detik (_s)
            data['t_trans_ms'].append(float(row['t_transformer_s']) * 1000)
            data['t_qis_ms'].append(float(row['t_qiskit_s']) * 1000)
            data['speedup'].append(float(row['speedup']))
    return data

def main():
    print("⏳ Membaca data hasil benchmark lama...")
    q1_data = load_benchmark_csv(CSV_Q1_PATH)
    q2_data = load_benchmark_csv(CSV_Q2_PATH)
    
    if not q1_data or not q2_data:
        print("❌ Gagal membuat grafik karena data CSV tidak lengkap atau tidak ditemukan.")
        return

    print("📊 Menghasilkan grafik gabungan 4-garis...")
    plt.figure(figsize=(11, 7))
    
    # Set standard grid & style
    plt.rcParams.update({'font.size': 11, 'axes.grid': True, 'grid.alpha': 0.25, 'grid.linestyle': '--',
                         'axes.axisbelow': True, 'figure.facecolor': 'white', 'axes.facecolor': 'white'})
    
    Ns = q1_data['N'] # Menggunakan basis N dari file [10, 50, 100, 500, 1000]

    # --- PLOT LINES ---
    # Metrik Q1 (Meyer-Wallach) — Rumpun warna Biru
    plt.loglog(Ns, q1_data['t_trans_ms'], 'o-', color='#1F77B4', lw=2.5, ms=9, label='$Q_1$ Transformer (GPU)')
    plt.loglog(Ns, q1_data['t_qis_ms'], 's-', color='#3498DB', lw=2.0, ms=8, linestyle='--', label='$Q_1$ Qiskit Simulation')
    
    # Metrik Q2 (Scott Order-2) — Rumpun warna Merah/Oranye
    plt.loglog(Ns, q2_data['t_trans_ms'], 'D-', color='#C0392B', lw=2.5, ms=8, label='$Q_2$ Transformer (GPU)')
    plt.loglog(Ns, q2_data['t_qis_ms'], '^-', color='#E67E22', lw=2.0, ms=9, linestyle='--', label='$Q_2$ Qiskit Simulation')
    
    # --- ANNOTATIONS (Anti-Tabrakan) ---
    for i, N in enumerate(Ns):
        # Text speedup Q1 diletakkan di atas garis Q1 Qiskit
        plt.annotate(f"{q1_data['speedup'][i]:.0f}×", 
                     xy=(N, q1_data['t_qis_ms'][i]), xytext=(0, 8), textcoords='offset points',
                     ha='center', fontsize=9.5, color='#1F77B4', fontweight='bold',
                     bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.75, edgecolor="none"))
        
        # Text speedup Q2 diletakkan di bawah garis Q2 Qiskit agar tidak tumpang tindih
        plt.annotate(f"{q2_data['speedup'][i]:.0f}×", 
                     xy=(N, q2_data['t_qis_ms'][i]), xytext=(0, -16), textcoords='offset points',
                     ha='center', fontsize=9.5, color='#C0392B', fontweight='bold',
                     bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.75, edgecolor="none"))

    # --- ELEMEN GRAFIK ---
    plt.xlabel('Number of Circuits ($N$)', fontsize=13, fontweight='bold', labelpad=10)
    plt.ylabel('Execution Time (ms)', fontsize=13, fontweight='bold', labelpad=10)
    plt.title('Unified Inference Speed Benchmark (6-Qubit System)', fontsize=14, fontweight='bold', pad=15)
    
    plt.legend(fontsize=10.5, frameon=True, facecolor='white', edgecolor='black', loc='upper left', ncol=2)
    plt.xlim(7, 1500)
    plt.tight_layout()
    
    plot_path = os.path.join(OUTPUT_DIR, "a_unified_inference_speed_comparison.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✨ Sukses! Grafik baru disimpan di: {plot_path}")

if __name__ == '__main__':
    main()