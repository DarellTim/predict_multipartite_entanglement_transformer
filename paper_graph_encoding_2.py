import os
import pickle
import numpy as np
import networkx as nx
from tqdm import tqdm

# HELPER FUnction
def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def save_pkl(data, path):
    with open(path, 'wb') as f:
        pickle.dump(data, f)

def No_QubitsGate(data):
    gatenum = len(data)
    tt = list(zip(*data))
    qubits = max(max(tt[1]), max(tt[2])) + 1
    return qubits, gatenum

def make_it_unique(arc, num_qubit):
    lists = [[] for _ in range(num_qubit)]
    final_list = []

    for gate in arc:  
        if gate[2] != gate[1]:  # Gerbang 2-qubit (CZ)
            if len(lists[gate[1]]) >= len(lists[gate[2]]):  
                lists[gate[1]].append(gate)  
                while len(lists[gate[1]]) > len(lists[gate[2]]):  
                    lists[gate[2]].append(0)
            else:  
                while len(lists[gate[1]]) < len(lists[gate[2]]):
                    lists[gate[1]].append(0)  
                lists[gate[1]].append(gate)  
                lists[gate[2]].append(0)  
        else:  # Gerbang 1-qubit (U3)
            lists[gate[1]].append(gate)

    depth = [len(lists[i]) for i in range(num_qubit)]
    max_depth = max(depth) if depth else 0
    
    for i in range(max_depth):
        for j in range(num_qubit):
            if depth[j] - 1 < i:
                continue
            if lists[j][i] != 0:
                final_list.append(lists[j][i])
    return final_list

def list_to_adj(data):
    max_qubits, max_gatenum = 6, 39
    res_adj = []
    res_graph = []
    
    for list_arc in tqdm(data, desc='Mengubah Sirkuit ke Graf (DAG)'):
        N = No_QubitsGate(list_arc)[0]
        list_arc = make_it_unique(list_arc, N)
        temp_op = []
        
        graph = nx.DiGraph()
        graph.add_node('start', label='start') 
        for j in range(len(list_arc)):  
            graph.add_node(j, label=list_arc[j])
        for j in range(len(list_arc), max_gatenum):  
            graph.add_node(j, label=[0,0,0])
        graph.add_node('end', label='end')  
        
        last = ['start' for _ in range(N)]  

        # Membangun Edges (Koneksi antar gate)
        for k in range(len(list_arc)):   
            if list_arc[k][1] == list_arc[k][2]:  
                graph.add_edge(last[list_arc[k][1]], k)
                last[list_arc[k][1]] = k
            else:  
                graph.add_edge(last[list_arc[k][1]], k)
                graph.add_edge(last[list_arc[k][2]], k)
                last[list_arc[k][1]] = k
                last[list_arc[k][2]] = k

        for _ in last:  
            graph.add_edge(_, 'end')

        gate_type = 2
        # Membangun Node Features (Gate Matrix)
        for node in graph.nodes:  
            if node == 'start':
                t1 = [0 for _ in range(gate_type + 2)]
                t2 = [1 for _ in range(N)] + [0 for _ in range(max_qubits - N)]
                t1[0] = 1 
                t1.extend(t2)
                temp_op.append(t1)
            elif node == 'end': 
                t1 = [0 for _ in range(gate_type + 2)]
                t2 = [1 for _ in range(N)] + [0 for _ in range(max_qubits - N)]
                t1[-1] = 1
                t1.extend(t2)
                temp_op.append(t1)
            else:
                t1 = [0 for _ in range(gate_type + 2)]
                t2 = [0 for _ in range(max_qubits)]
                if node < len(list_arc): 
                    t1[int(graph.nodes[node]['label'][0])] = 1 # One-hot jenis gate
                    t2[int(graph.nodes[node]['label'][1])] = 1 # One-hot posisi qubit
                    t2[int(graph.nodes[node]['label'][2])] = 1 
                t1.extend(t2)
                temp_op.append(t1)
                
        # Membangun Adjacency Matrix
        temp_adj = nx.adjacency_matrix(graph).todense()
        res_adj.append(temp_adj)
        res_graph.append(temp_op)

    return res_graph, res_adj

# Data collector
def dataset(qubit, gate_range, base_path):
    totalCir = []
    totalEnt = []

    for gate_number in gate_range:
        # Load Sirkuit Mentah
        circuit_path = os.path.join(base_path, f'qubit-{qubit}', 'list_cir', f'gate-number-{gate_number}.pkl')
        circuit = load_pkl(circuit_path)
        
        lists = []
        for temps in circuit:
            tempList = []
            for gate in temps:
                if gate.qubits == 1:
                    tempList.append([1] + 2 * gate.act_on)
                else:
                    tempList.append([2] + gate.act_on)
            lists.append(tempList)
            
        # Load groundtruth
        ent_path = os.path.join(base_path, f'qubit-{qubit}', 'Entanglement', f'gate-number-{gate_number}.pkl')
        ent_vals = load_pkl(ent_path)
        
        totalCir.extend(lists)
        #  array combined: [qubit, gate_number, nilai_entanglement]
        a1 = np.repeat(qubit, (len(ent_vals),))
        a2 = np.repeat(gate_number, (len(ent_vals),))
        express = np.c_[a1, a2, ent_vals]
        totalEnt.extend(express)

    return totalCir, totalEnt

def process_and_save(qubit_label, gate_configs, base_path):
    print(f"\n{'='*50}\n Memproses Kombinasi Qubit: {qubit_label}\n{'='*50}")
    list_arc_all = []
    exp_arc_all = []
    
    for q, g_range in gate_configs:
        list_arc, exp_arc = dataset(q, g_range, base_path)
        list_arc_all.extend(list_arc)
        exp_arc_all.extend(exp_arc)

    # Transformasi jadi Graf
    res_graph, res_adj = list_to_adj(list_arc_all)
    
    # Simpan ke folder Graph_Entanglement
    save_dir = os.path.join(base_path, f'qubit-{qubit_label}', 'Graph_Entanglement')
    os.makedirs(save_dir, exist_ok=True)
    
    save_pkl(list_arc_all, os.path.join(save_dir, 'list_circuit.pkl'))
    save_pkl(exp_arc_all, os.path.join(save_dir, 'list_ent.pkl')) # Label kita namakan list_ent.pkl
    save_pkl(res_graph, os.path.join(save_dir, 'list_graph.pkl'))
    save_pkl(res_adj, os.path.join(save_dir, 'list_adj.pkl'))
    
    print(f" Data untuk {qubit_label} berhasil dikonversi dan disimpan di: {save_dir}")

def main():
    BASE_DIR = "GeneratedCircuits"
    
    configs = {
        "4": [(4, range(10, 30))],
        "5": [(5, range(15, 35))],
        "6": [(6, range(20, 40))],
        "Mix": [
            (4, range(10, 30)),
            (5, range(15, 35)),
            (6, range(20, 40))
        ]
    }

    for label, conf in configs.items():
        process_and_save(label, conf, BASE_DIR)
        
    print("\n Sfinished")

if __name__ == '__main__':
    main()