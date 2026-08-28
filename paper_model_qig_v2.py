
import torch
import torch.nn as nn


def _encoder(node_dim, n_nodes, hidden, nhead, num_layers):
    layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=nhead, batch_first=True)
    return nn.ModuleDict(dict(
        node_emb=nn.Linear(node_dim, hidden, bias=False),
        pos=nn.Linear(n_nodes, hidden),
        tf=nn.TransformerEncoder(layer, num_layers=num_layers),
    ))


class QIGModel(nn.Module):
    def __init__(self, arg):
        super().__init__()
        self.variant = getattr(arg, "variant", "fusion")
        h = arg.hidden_dim
        drop = arg.dropratio if getattr(arg, "dropout", False) else 0.0
        v = self.variant

        gn, gd = arg.gate_nodes, arg.gate_dim           # gate-level DAG nodes / feature dim
        qn, qd = arg.qig_nodes, arg.qig_dim             # qubit-graph nodes / feature dim

        if v in ("gate", "gate_big", "fusion", "gate_gate"):
            self.gate = _encoder(gd, gn, h, arg.nhead, arg.num_layers)
        if v in ("qig", "fusion"):
            self.qig = _encoder(qd, qn, h, arg.nhead, arg.num_layers)
        if v == "gate_gate":
            self.gate2 = _encoder(gd, gn, h, arg.nhead, arg.num_layers)

        in_dim = h * (2 if v in ("fusion", "gate_gate") else 1)
        self.head = nn.Sequential(
            nn.Linear(in_dim, h), nn.LeakyReLU(0.01), nn.Dropout(drop), nn.Linear(h, 1)
        )

    @staticmethod
    def _run(enc, node, adj):
        x = enc["node_emb"](node.float()) + enc["pos"](adj.float())
        return enc["tf"](x).mean(dim=1)                 # mean-pool -> [B, hidden] (node-count agnostic)

    def forward(self, ops=None, adj=None, qnode=None, qadj=None):
        v = self.variant
        if v in ("gate", "gate_big"):
            z = self._run(self.gate, ops, adj)
        elif v == "qig":
            z = self._run(self.qig, qnode, qadj)
        elif v == "fusion":
            z = torch.cat([self._run(self.gate, ops, adj), self._run(self.qig, qnode, qadj)], dim=1)
        elif v == "gate_gate":
            z = torch.cat([self._run(self.gate, ops, adj), self._run(self.gate2, ops, adj)], dim=1)
        else:
            raise ValueError(f"unknown variant {v}")
        return torch.sigmoid(self.head(z)).view(-1)