import torch.nn as nn

from torch import Tensor


class AnchorAlignmentModule(nn.Module):
    def __init__(self, embed_dims):
        super(AnchorAlignmentModule, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
        )

    def forward(self, x) -> Tensor:
        identity = x
        out = self.layer(x)
        # skip-connection, no in-place operation, to preserve original data in the computation graph for backpropagation!
        out = out + identity
        return out