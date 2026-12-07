import torch
from torch import nn


class GraphLayer(nn.Module):
    def __init__(self, hidden, adjacency):
        super().__init__()
        self.self_projection = nn.Linear(hidden, hidden)
        self.message_projection = nn.Linear(hidden, hidden, bias=False)
        self.gate = nn.Linear(2 * hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.register_buffer("adjacency", adjacency)

    def forward(self, nodes):
        adjacency = self.adjacency.to(dtype=nodes.dtype, device=nodes.device)
        messages = torch.einsum("ij,btjh->btih", adjacency, nodes)
        degree = adjacency.sum(dim=-1).clamp_min(1.0).view(1, 1, -1, 1)
        messages = messages / degree
        proposal = torch.tanh(self.self_projection(nodes) + self.message_projection(messages))
        gate = torch.sigmoid(self.gate(torch.cat([nodes, messages], dim=-1)))
        return self.norm(nodes + gate * proposal)
