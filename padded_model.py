

import torch
import torch.nn as nn
import torch.nn.functional as F


class PaddedTransformerPredictor(nn.Module):
    """
    Transformer with configurable max_nodes — allows training on 4/5/6-qubit
    (padded to max_nodes) and zero-shot evaluation on 8-qubit.
    """
    
    def __init__(self, arg, max_nodes=70, feat_dim=12):
        super().__init__()
        self.max_nodes = max_nodes
        self.feat_dim = feat_dim
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=arg.hidden_dim,
            nhead=arg.nhead,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=arg.num_layers
        )
        
        self.gate_embedding = nn.Linear(feat_dim, arg.hidden_dim, bias=False)
        self.positional_mlp = nn.Linear(max_nodes, arg.hidden_dim)
        
        self.fc1 = nn.Linear(arg.hidden_dim, 1)
        self.drop = nn.Dropout(
            p=arg.dropratio if hasattr(arg, 'dropout') and arg.dropout else 0.0
        )
        self.fc2 = nn.Linear(max_nodes, 1)
    
    def forward(self, ops, adj):
        ops = ops.float()
        adj = adj.float()
        
        operational = self.gate_embedding(ops)
        positional = self.positional_mlp(adj)
        input_feature = operational + positional
        
        output_feature = self.transformer_encoder(input_feature)
        
        out = self.fc1(output_feature)
        out = self.drop(out)
        out = out.view(out.size(0), -1)
        out = F.leaky_relu(out, negative_slope=0.01)
        out = self.fc2(out)
        out = out.view(-1)
        out = torch.sigmoid(out)
        return out