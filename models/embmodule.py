"""
GNN-based modules used in the architecture of MP-TG models

"""

import math

import torch_geometric.nn
from torch_geometric.nn import TransformerConv
import torch


class MGraphAttentionEmbedding(torch.nn.Module):
    """
    Reference:
    - https://github.com/pyg-team/pytorch_geometric/blob/master/examples/tgn.py
    """
    def __init__(self, in_channels, out_channels, msg_dim, time_enc, dropout=0.1):
        super().__init__()
        self.time_enc = time_enc

        edge_dim = msg_dim + time_enc.out_channels
        self.conv = TransformerConv(in_channels, out_channels // 2, heads=2, dropout=dropout, edge_dim=edge_dim)

    def forward(self, x, last_update, edge_index, t, msg):
        rel_t = last_update[edge_index[0]] - t
        rel_t_enc = self.time_enc(rel_t.to(x.dtype))
        edge_attr = torch.cat([rel_t_enc, msg], dim=-1)

        res = self.conv(x, edge_index, edge_attr)
        
        return res

