"""Failure-probability critics with the historical MC Q architecture."""

import torch
from torch import nn


def mlp(input_dim):
    layers = []
    for _ in range(3):
        layers.extend((nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.SiLU()))
        input_dim = 256
    return nn.Sequential(*layers, nn.Linear(input_dim, 1))


class FailureQ(nn.Module):
    def __init__(self, norm):
        super().__init__()
        for name in ('state_mean', 'state_scale', 'action_mean', 'action_scale'):
            self.register_buffer(name, torch.as_tensor(norm[name], dtype=torch.float32).clone())
        self.net = mlp(1536 + 1 + 14 + 140)

    def forward(self, features, state, action, remaining_time):
        x = torch.cat((features, remaining_time,
                       (state - self.state_mean) / self.state_scale,
                       ((action - self.action_mean) / self.action_scale).flatten(1)), dim=1)
        return self.net(x).flatten()


class FailureV(nn.Module):
    def __init__(self, norm):
        super().__init__()
        for name in ('state_mean', 'state_scale'):
            self.register_buffer(name, torch.as_tensor(norm[name], dtype=torch.float32).clone())
        self.net = mlp(1536 + 1 + 14)

    def forward(self, features, state, remaining_time):
        x = torch.cat((features, remaining_time,
                       (state - self.state_mean) / self.state_scale), dim=1)
        return self.net(x).flatten()
