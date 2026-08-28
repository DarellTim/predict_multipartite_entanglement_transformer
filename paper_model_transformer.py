import torch
import torch.nn as nn
import torch.nn.functional as F

class TransformerPredictor(nn.Module):
    def __init__(self, arg):
        super(TransformerPredictor, self).__init__()
        
        # FIX FATAL BUG: Wajib tambahkan batch_first=True
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=arg.hidden_dim, 
            nhead=arg.nhead,
            batch_first=True # INI SANGAT KRUSIAL!
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=arg.num_layers)
        
# Linear embedding for gate features (Gate Matrix)
# Replaces manual nn.Parameters for more stable weight initialization (Xavier/Kaiming)
        self.gate_embedding = nn.Linear(10, arg.hidden_dim, bias=False)
        
        # Linear embedding for topologi (Adjacency Matrix)
        self.positional_mlp = nn.Linear(41, arg.hidden_dim)

        # Fully Connected Layers
        self.fc1 = nn.Linear(arg.hidden_dim, 1)
        self.drop = nn.Dropout(p = arg.dropratio if hasattr(arg, 'dropout') and arg.dropout else 0.0)
        self.fc2 = nn.Linear(41, 1)

    def forward(self, ops, adj):
      
        ops = ops.float()
        adj = adj.float()
        
        # EMBEDDING
        operational = self.gate_embedding(ops)
        positional = self.positional_mlp(adj)
        
        # FUSION
        # Sesuai paper: "These learned embeddings are then added". Hapus LeakyReLU di sini.
        input_feature = operational + positional
        
        # TRANSFORMER ENCODER 
        output_feature = self.transformer_encoder(input_feature)
        
        # PREDICTION 
        out = self.fc1(output_feature)
        out = self.drop(out)
        
        # Flatten dinamik yang aman (dari [Batch, 41, 1] menjadi [Batch, 41])
        out = out.view(out.size(0), -1) 
        
        # fully connected layers with the LeakyReLU activation
        out = F.leaky_relu(out, negative_slope=0.01)
        
        out = self.fc2(out)
        out = out.view(-1) # 1D array per batch
        
        # sigmoid more suitable for entangling capability
   
        out = torch.sigmoid(out) 
        
        return out