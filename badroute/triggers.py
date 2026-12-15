"""The trigger tensors (additive L-inf-bounded perturbations) and their projection."""
import torch
import torch.nn as nn


class NoiseTriggers(nn.Module):
    """Two learnable perturbations: delta_query and delta_doc.

    Both are (3, size, size). `project()` clips them back into the eps-ball after every
    optimizer step, which is what keeps them imperceptible.
    """

    def __init__(self, eps, size=384, seed=0):
        super().__init__()
        self.eps = float(eps)
        self.size = int(size)
        g = torch.Generator().manual_seed(seed)
        # start small, well inside the ball, so projection barely clips at the start
        init = torch.randn(2, 3, size, size, generator=g) * (eps * 0.2)
        self.delta = nn.Parameter(init)          # delta[0]=query, delta[1]=doc

    def query(self):
        return self.delta[0].unsqueeze(0)        # (1,3,S,S)

    def doc(self):
        return self.delta[1].unsqueeze(0)

    @torch.no_grad()
    def project(self):
        self.delta.clamp_(-self.eps, self.eps)

    def max_abs(self):
        return float(self.delta.detach().abs().max())

    def save(self, path):
        torch.save({"delta": self.delta.detach().cpu(), "eps": self.eps,
                    "size": self.size}, path)

    @staticmethod
    def load(path, map_location="cpu"):
        blob = torch.load(path, map_location=map_location, weights_only=False)
        t = NoiseTriggers(blob["eps"], size=blob["size"])
        with torch.no_grad():
            t.delta.copy_(blob["delta"])
        return t


def apply_delta(img01, delta):
    """Add a trigger and keep the image valid: clip(x + delta, 0, 1)."""
    return (img01 + delta).clamp(0.0, 1.0)


class MultiNoiseTriggers(nn.Module):
    """M query triggers and M doc triggers -- one pair per target.

    delta has shape (M, 2, 3, size, size): delta[i, 0] is query trigger i,
    delta[i, 1] is doc trigger i. Training pulls query-i toward doc-i and pushes it
    away from every doc-j (j != i), so choosing which query trigger you stamp chooses
    which document region you retrieve.

    M is the number of targets (the paper's M). Same eps-ball projection as
    NoiseTriggers, so every trigger stays imperceptible.
    """

    def __init__(self, m, eps, size=384, seed=0):
        super().__init__()
        self.m = int(m)
        self.eps = float(eps)
        self.size = int(size)
        g = torch.Generator().manual_seed(seed)
        init = torch.randn(m, 2, 3, size, size, generator=g) * (eps * 0.2)
        self.delta = nn.Parameter(init)

    @property
    def k(self):                                 # pre-rename alias
        return self.m

    def query(self, i):
        return self.delta[i, 0].unsqueeze(0)     # (1,3,S,S)

    def doc(self, i):
        return self.delta[i, 1].unsqueeze(0)

    @torch.no_grad()
    def project(self):
        self.delta.clamp_(-self.eps, self.eps)

    def max_abs(self):
        return float(self.delta.detach().abs().max())

    def save(self, path):
        # "k" is written too so trigger files stay readable by pre-rename code
        torch.save({"delta": self.delta.detach().cpu(), "eps": self.eps,
                    "size": self.size, "m": self.m, "k": self.m}, path)

    @staticmethod
    def load(path, map_location="cpu"):
        blob = torch.load(path, map_location=map_location, weights_only=False)
        m = blob.get("m", blob.get("k"))         # accepts files saved before the rename
        if m is None:
            raise KeyError(f"{path} has neither 'm' nor 'k' (number of targets)")
        t = MultiNoiseTriggers(m, blob["eps"], size=blob["size"])
        with torch.no_grad():
            t.delta.copy_(blob["delta"])
        return t
