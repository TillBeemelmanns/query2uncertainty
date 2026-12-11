"""Fast inference for the per-class Normalizing Flows fitted by nf_fit.py.

tools/nf_fit.py trains one normflows.NormalizingFlow per class, each made of
[AffineCouplingBlock, Permute('swap')] * num_layers on top of a DiagGaussian.
Evaluating the 10 flows one after another launches thousands of tiny kernels.
StackedNF stacks the weights of all class flows and evaluates them together
with batched matmuls (same math, ~10x fewer kernel launches).
"""
import math

import torch


class StackedNF(torch.nn.Module):

    def __init__(self, nf_models, prior_log_prob):
        super().__init__()
        couplings = [[f for f in m.flows if type(f).__name__ == 'AffineCouplingBlock'] for m in nf_models]
        for m in nf_models:
            for f in m.flows:
                assert type(f).__name__ in ('AffineCouplingBlock', 'Permute'), type(f).__name__
                if type(f).__name__ == 'Permute':
                    assert f.mode == 'swap', f.mode
        num_layers = len(couplings[0])

        # Linear weights of the coupling MLPs, stacked as [layer, class, out, in] / [layer, class, out]
        for i, linear_idx in enumerate((0, 2, 4)):  # MLP: Linear, LeakyReLU(0), Linear, LeakyReLU(0), Linear
            linears = [[c[l].flows[1].param_map.net[linear_idx] for c in couplings] for l in range(num_layers)]
            self.register_buffer(f'weight{i}', torch.stack([torch.stack([m.weight.detach() for m in row]) for row in linears]))
            self.register_buffer(f'bias{i}', torch.stack([torch.stack([m.bias.detach() for m in row]) for row in linears]))

        self.register_buffer('loc', torch.stack([m.q0.loc.detach().reshape(-1) for m in nf_models]))  # [C, D]
        self.register_buffer('log_scale', torch.stack([m.q0.log_scale.detach().reshape(-1) for m in nf_models]))
        self.register_buffer('prior_log_prob', torch.as_tensor(prior_log_prob).detach().clone())
        self.num_layers = num_layers
        # Order of flows in each model (normflows evaluates log_prob in reverse order)
        self.flow_types = [type(f).__name__ for f in nf_models[0].flows]

    def class_log_prob(self, x):
        """x: [N, D] -> log p(x | class) for every class: [N, C]."""
        num_classes = self.loc.shape[0]
        z = x.unsqueeze(0).expand(num_classes, -1, -1)  # [C, N, D]
        half = z.shape[-1] // 2
        log_det = torch.zeros(z.shape[:2], dtype=x.dtype, device=x.device)
        layer = self.num_layers
        for flow_type in reversed(self.flow_types):
            z1, z2 = z[..., :half], z[..., half:]
            if flow_type == 'Permute':  # swap halves (self-inverse for even D)
                z = torch.cat([z2, z1], dim=-1)
                continue
            layer -= 1
            h = z1
            for i in range(3):
                weight, bias = getattr(self, f'weight{i}')[layer], getattr(self, f'bias{i}')[layer]
                h = torch.baddbmm(bias.unsqueeze(1), h, weight.transpose(1, 2))
                if i < 2:
                    h = torch.relu(h)
            shift, scale = h[..., 0::2], h[..., 1::2]
            z = torch.cat([z1, (z2 - shift) * torch.exp(-scale)], dim=-1)
            log_det = log_det - scale.sum(-1)
        # DiagGaussian base distribution
        log_scale = self.log_scale.unsqueeze(1)
        log_base = -0.5 * z.shape[-1] * math.log(2 * math.pi) - torch.sum(
            log_scale + 0.5 * ((z - self.loc.unsqueeze(1)) * torch.exp(-log_scale)) ** 2, dim=-1)
        return (log_base + log_det).T

    def forward(self, x):
        """x: [N, D] -> mixture log density logsumexp_c(log p(x|c) + log p(c)): [N]."""
        return torch.logsumexp(self.class_log_prob(x) + self.prior_log_prob, dim=-1)
