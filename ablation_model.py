

import torch
import torch.nn as nn
import torch.nn.functional as F


class AblationTransformerPredictor(nn.Module):
    """
    Transformer predictor with selectable DAG-encoding variant.
    
    Parameters
    ----------
    arg : argparse.Namespace or similar
        Must have: hidden_dim, nhead, num_layers, dropratio, dropout
    encoding_variant : str
        One of {'directed', 'undirected', 'none'}.
    """
    
    def __init__(self, arg, encoding_variant='directed'):
        super().__init__()
        
        assert encoding_variant in ('directed', 'undirected', 'none'), \
            f"Unknown variant: {encoding_variant}"
        self.encoding_variant = encoding_variant
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=arg.hidden_dim,
            nhead=arg.nhead,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=arg.num_layers
        )
        
        # Gate features embedding (same as original)
        self.gate_embedding = nn.Linear(10, arg.hidden_dim, bias=False)
        
        # Positional embedding from adjacency
        # Only used when encoding_variant != 'none'
        if encoding_variant != 'none':
            self.positional_mlp = nn.Linear(41, arg.hidden_dim)
        else:
            self.positional_mlp = None
        
        self.fc1 = nn.Linear(arg.hidden_dim, 1)
        self.drop = nn.Dropout(
            p=arg.dropratio if hasattr(arg, 'dropout') and arg.dropout else 0.0
        )
        self.fc2 = nn.Linear(41, 1)
    
    def forward(self, ops, adj):
        ops = ops.float()
        adj = adj.float()
        
        operational = self.gate_embedding(ops)
        
        # Apply selected encoding variant to adjacency
        if self.encoding_variant == 'directed':
            adj_in = adj
        elif self.encoding_variant == 'undirected':
            # Symmetrize: undirected version of the DAG
            adj_in = adj + adj.transpose(-1, -2)
            # Clamp to {0, 1} in case both directions existed (shouldn't for DAG)
            adj_in = torch.clamp(adj_in, max=1.0)
        elif self.encoding_variant == 'none':
            adj_in = None
        
        if self.positional_mlp is not None and adj_in is not None:
            positional = self.positional_mlp(adj_in)
            input_feature = operational + positional
        else:
            # No PE: only gate features
            input_feature = operational
        
        output_feature = self.transformer_encoder(input_feature)
        
        out = self.fc1(output_feature)
        out = self.drop(out)
        out = out.view(out.size(0), -1)
        out = F.leaky_relu(out, negative_slope=0.01)
        out = self.fc2(out)
        out = out.view(-1)
        out = torch.sigmoid(out)
        return out