"""Shared shoes critic with independently supervised MC return and failure heads."""

import torch
from torch import nn


class DualHead(nn.Module):
    def __init__(self, norm):
        super().__init__()
        for name in ('state_mean', 'state_scale', 'action_mean', 'action_scale'):
            self.register_buffer(name, torch.as_tensor(norm[name], dtype=torch.float32).clone())
        width = 1536 + 1 + 14 + 140
        layers = []
        for _ in range(3):
            layers.extend((nn.Linear(width, 256), nn.LayerNorm(256), nn.SiLU()))
            width = 256
        self.backbone = nn.Sequential(*layers)
        self.mc_head = nn.Linear(256, 1)
        self.failure_head = nn.Linear(256, 1)

    def forward(self, features, state, action, remaining_time):
        values = torch.cat((features, remaining_time,
                            (state - self.state_mean) / self.state_scale,
                            ((action - self.action_mean) / self.action_scale).flatten(1)), dim=1)
        hidden = self.backbone(values)
        return self.mc_head(hidden).flatten(), self.failure_head(hidden).flatten()


class HeadView(nn.Module):
    """Expose a selected risk head to the established geometry diagnostics."""

    def __init__(self, model, head):
        super().__init__()
        self.model = model
        self.head = head

    def forward(self, features, state, action, remaining_time):
        mc, failure = self.model(features, state, action, remaining_time)
        return -mc if self.head == 'mc' else failure


def equal_rank_risk(mc, failure):
    """Average within-pool ordinal ranks; larger numbers mean greater risk."""
    if mc.shape != failure.shape or mc.ndim != 1:
        raise ValueError('Expected aligned 1D candidate scores')
    if len(mc) < 2:
        raise ValueError('A candidate pool needs at least two actions')
    count = len(mc)
    mc_rank = torch.argsort(torch.argsort(-mc, stable=True), stable=True).float() / (count - 1)
    failure_rank = torch.argsort(torch.argsort(failure, stable=True), stable=True).float() / (count - 1)
    return .5 * (mc_rank + failure_rank)
