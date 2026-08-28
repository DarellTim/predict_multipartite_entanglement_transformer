import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerPredictor(nn.Module):
    """
    Graph-transformer predictor with optional ENTANGLEMENT-AWARE EDGE-TYPED DAG encoding.

    Set arg.edge_typed = True  -> H_pos = A_CZ · W_CZ + A_seq · W_seq + b_pos
        arg.edge_typed = False -> H_pos = A · W_pos + b_pos   (identical to the original model;
                                                               use this as the ablation baseline)

    A_CZ  = edges whose TARGET node is a CZ gate  (the two qubits fed into each entangling gate)
    A_seq = all remaining edges                    (single-qubit / sequential information flow)
    A_CZ + A_seq = A  (exact partition; verified against the encoding).

    CZ nodes are detected from the one-hot gate-type block of the gate matrix:
    column index 2 == 1  ->  node is a CZ gate   (0=start, 1=U3, 2=CZ, 3=end).
    Because the split is computed on-the-fly from (ops, adj), NO dataset regeneration is needed.
    """

    # ---- structural constants (match the encoding: start + 39 padded gates + end) ----
    N_NODES  = 41   # M
    GATE_DIM = 10   # gate-type one-hot(4) + qubit one-hot(6)
    CZ_COL   = 2    # column index of the CZ indicator in the gate matrix

    def __init__(self, arg):
        super(TransformerPredictor, self).__init__()

        self.edge_typed = getattr(arg, 'edge_typed', True)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=arg.hidden_dim,
            nhead=arg.nhead,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=arg.num_layers)

        # gate-feature embedding (unchanged)
        self.gate_embedding = nn.Linear(self.GATE_DIM, arg.hidden_dim, bias=False)

        # topology embedding
        if self.edge_typed:
            # two typed projections. Bias kept ONCE (on the sequential branch) to preserve b_pos.
            self.pos_cz  = nn.Linear(self.N_NODES, arg.hidden_dim, bias=False)  # W_CZ
            self.pos_seq = nn.Linear(self.N_NODES, arg.hidden_dim, bias=True)   # W_seq + b_pos
        else:
            self.positional_mlp = nn.Linear(self.N_NODES, arg.hidden_dim)       # original Eq.12

        # heads (unchanged)
        self.fc1  = nn.Linear(arg.hidden_dim, 1)
        self.drop = nn.Dropout(p=arg.dropratio if hasattr(arg, 'dropout') and arg.dropout else 0.0)
        self.fc2  = nn.Linear(self.N_NODES, 1)

    def _split_adj(self, ops, adj):
        """Split adjacency into (entangling, local) using the CZ indicator in ops."""
        cz_mask = (ops[:, :, self.CZ_COL] > 0.5).float()   # [B, M] : 1 where node is CZ
        cz_as_target = cz_mask.unsqueeze(1)                 # [B, 1, M] -> masks the TARGET (column) axis
        adj_cz  = adj * cz_as_target                        # keep only edges entering a CZ node
        adj_seq = adj - adj_cz                              # everything else
        return adj_cz, adj_seq

    def forward(self, ops, adj):
        ops = ops.float()
        adj = adj.float()

        operational = self.gate_embedding(ops)

        if self.edge_typed:
            adj_cz, adj_seq = self._split_adj(ops, adj)
            positional = self.pos_cz(adj_cz) + self.pos_seq(adj_seq)
        else:
            positional = self.positional_mlp(adj)

        input_feature  = operational + positional
        output_feature = self.transformer_encoder(input_feature)

        out = self.fc1(output_feature)
        out = self.drop(out)
        out = out.view(out.size(0), -1)
        out = F.leaky_relu(out, negative_slope=0.01)
        out = self.fc2(out)
        out = out.view(-1)
        out = torch.sigmoid(out)
        return out