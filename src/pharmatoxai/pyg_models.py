"""Native PyG neural encoders (optional dependency)."""
import torch
from torch import nn
from torch_geometric.nn import GINEConv, global_mean_pool


class MolecularGNN(nn.Module):
    def __init__(self, node_dim=44, edge_dim=14, hidden_dim=128, layers=3, dropout=0.2):
        super().__init__()
        self.input = nn.Linear(node_dim, hidden_dim)
        self.convs = nn.ModuleList([
            GINEConv(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                   nn.Linear(hidden_dim, hidden_dim)), edge_dim=edge_dim)
            for _ in range(layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, data, return_embeddings=False):
        x = self.input(data.x)
        for conv, norm in zip(self.convs, self.norms):
            x = norm(x + self.dropout(conv(x, data.edge_index, data.edge_attr).relu()))
        z = global_mean_pool(x, data.batch)
        pred = self.head(z).squeeze(-1)
        return (pred, z) if return_embeddings else pred
