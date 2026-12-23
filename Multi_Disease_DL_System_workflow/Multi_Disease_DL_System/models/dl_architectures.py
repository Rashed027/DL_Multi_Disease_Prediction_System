"""Exact PyTorch architectures copied from the supplied DL6 notebook.
These definitions are used to rebuild best_model.pt checkpoints.
"""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# ============================================================
# 3. THE 6 DEEP-LEARNING ARCHITECTURES (PyTorch)
#    1 ANN/MLP | 2 TabNet | 3 FT-Transformer | 4 NODE | 5 Autoencoder+MLP | 6 1D-CNN
# ============================================================

class TabModule(nn.Module):
    """Base class: every model maps (batch, n_features) -> logits (batch, n_classes).
    A model may expose an auxiliary training loss through self._aux."""
    _aux = None
    def aux_loss(self):
        return self._aux if self._aux is not None else 0.0


# ---------------------------------------------------------------- 1. ANN / MLP
class MLP(TabModule):
    def __init__(self, n_feat, n_classes, hidden=(128, 64, 32), drop=0.2):
        super().__init__()
        layers, d = [], n_feat
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(drop)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------- 2. TabNet
class Sparsemax(nn.Module):
    """Sparsemax over the last dimension (Martins & Astudillo, 2016)."""
    def forward(self, x):
        x = x - x.max(dim=-1, keepdim=True)[0]
        zs = torch.sort(x, dim=-1, descending=True)[0]
        rng = torch.arange(1, x.size(-1) + 1, device=x.device, dtype=x.dtype)
        cs = zs.cumsum(-1)
        support = (1 + rng * zs) > cs
        k = support.sum(dim=-1, keepdim=True)
        tau = (cs.gather(-1, k - 1) - 1) / k.to(x.dtype)
        return torch.clamp(x - tau, min=0)

class GLUBlock(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.fc = nn.Linear(d_in, 2 * d_out, bias=False)
        self.bn = nn.BatchNorm1d(2 * d_out)
    def forward(self, x):
        return F.glu(self.bn(self.fc(x)), dim=-1)

class TabNet(TabModule):
    """Compact TabNet (Arik & Pfister, AAAI 2021): sequential attention with sparse feature masks,
    shared + step-specific GLU feature transformers, prior scales, sparsity (entropy) regulariser."""
    def __init__(self, n_feat, n_classes, n_d=8, n_a=8, n_steps=3, gamma=1.3,
                 n_shared=2, n_ind=2, lambda_sparse=1e-3):
        super().__init__()
        self.n_d, self.n_a, self.n_steps, self.gamma, self.lambda_sparse = n_d, n_a, n_steps, gamma, lambda_sparse
        dim = n_d + n_a
        self.bn = nn.BatchNorm1d(n_feat)
        self.shared = nn.ModuleList([GLUBlock(n_feat if i == 0 else dim, dim) for i in range(n_shared)])
        mk = lambda: nn.ModuleList([GLUBlock(dim, dim) for _ in range(n_ind)])
        self.init_ind = mk()
        self.step_ind = nn.ModuleList([mk() for _ in range(n_steps)])
        self.att_fc = nn.ModuleList([nn.Linear(n_a, n_feat, bias=False) for _ in range(n_steps)])
        self.att_bn = nn.ModuleList([nn.BatchNorm1d(n_feat) for _ in range(n_steps)])
        self.sparsemax = Sparsemax()
        self.head = nn.Linear(n_d, n_classes)
        self._expl = None
    def _transform(self, x, ind):
        s = math.sqrt(0.5)
        x = self.shared[0](x)
        for blk in self.shared[1:]:
            x = (x + blk(x)) * s
        for blk in ind:
            x = (x + blk(x)) * s
        return x
    def forward(self, x):
        x = self.bn(x)
        prior = torch.ones_like(x)
        a = self._transform(x, self.init_ind)[:, self.n_d:]
        agg, ent, expl = 0.0, 0.0, torch.zeros_like(x)
        for i in range(self.n_steps):
            m = self.sparsemax(self.att_bn[i](self.att_fc[i](a)) * prior)      # feature mask of step i
            prior = prior * (self.gamma - m)
            ent = ent + (-m * torch.log(m + 1e-10)).sum(1).mean()
            out = self._transform(m * x, self.step_ind[i])
            d = F.relu(out[:, :self.n_d]); a = out[:, self.n_d:]
            agg = agg + d
            expl = expl + d.sum(1, keepdim=True) * m                           # step importance x mask
        self._aux = self.lambda_sparse * ent / self.n_steps if self.training else None
        self._expl = expl.detach()
        return self.head(agg)


# ---------------------------------------------------------------- 3. FT-Transformer
class FTTransformer(TabModule):
    """Feature Tokenizer + Transformer (Gorishniy et al., NeurIPS 2021) for numerical features."""
    def __init__(self, n_feat, n_classes, d=64, heads=4, layers=2, ff_mult=2, drop=0.1):
        super().__init__()
        bound = 1 / math.sqrt(d)
        self.weight = nn.Parameter(torch.empty(n_feat, d).uniform_(-bound, bound))   # one embedding per feature
        self.bias   = nn.Parameter(torch.empty(n_feat, d).uniform_(-bound, bound))
        self.cls    = nn.Parameter(torch.empty(1, 1, d).uniform_(-bound, bound))
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=d * ff_mult,
                                         dropout=drop, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, n_classes))
    def forward(self, x):
        tok = x.unsqueeze(-1) * self.weight + self.bias                   # (B, F, d)
        tok = torch.cat([self.cls.expand(x.size(0), -1, -1), tok], dim=1)  # prepend [CLS]
        return self.head(self.encoder(tok)[:, 0])


# ---------------------------------------------------------------- 4. NODE
class ODST(nn.Module):
    """Oblivious Decision Sub-Tree layer (soft, differentiable) used by NODE."""
    def __init__(self, in_f, n_trees, depth, tree_dim):
        super().__init__()
        self.sparsemax = Sparsemax()
        self.feature_logits = nn.Parameter(torch.randn(n_trees, depth, in_f) * 0.5)
        self.thresholds     = nn.Parameter(torch.randn(n_trees, depth) * 0.5)
        self.log_temps      = nn.Parameter(torch.zeros(n_trees, depth))
        self.response       = nn.Parameter(torch.randn(n_trees, tree_dim, 2 ** depth) * 0.1)
        codes = ((torch.arange(2 ** depth).unsqueeze(1) >> torch.arange(depth)) & 1).float()
        self.register_buffer("codes", codes)                                   # (leaves, depth)
    def forward(self, x):
        sel = self.sparsemax(self.feature_logits)                              # (T, D, in_f) soft feature choice
        xf = torch.einsum("bi,tdi->btd", x, sel)
        z = (xf - self.thresholds) * torch.exp(-self.log_temps)
        c = torch.clamp(0.5 * z + 0.5, 0, 1).unsqueeze(2)                     # prob. of going right  (B,T,1,D)
        p = self.codes * c + (1 - self.codes) * (1 - c)                        # (B,T,L,D)
        leaf = p.prod(-1)                                                      # (B,T,L)
        return torch.einsum("btl,tcl->btc", leaf, self.response)              # (B,T,tree_dim)

class NODE(TabModule):
    """Neural Oblivious Decision Ensembles (Popov et al., ICLR 2020): densely connected ODST layers."""
    def __init__(self, n_feat, n_classes, n_layers=3, n_trees=64, depth=4, tree_dim=3):
        super().__init__()
        self.layers = nn.ModuleList()
        in_f = n_feat
        for i in range(n_layers):
            last = (i == n_layers - 1)
            self.layers.append(ODST(in_f, n_trees, depth, n_classes if last else tree_dim))
            in_f += n_trees * tree_dim
    def forward(self, x):
        h = x
        for i, layer in enumerate(self.layers):
            out = layer(h)
            if i == len(self.layers) - 1:
                return out.mean(1)                                             # average over trees -> logits
            h = torch.cat([h, out.flatten(1)], dim=1)                          # dense connections


# ---------------------------------------------------------------- 5. Autoencoder + MLP
class AEMLP(TabModule):
    """Denoising autoencoder is pre-trained on the training features (unsupervised);
    the encoder + an MLP classifier are then fine-tuned jointly (CE + 0.1 * reconstruction)."""
    def __init__(self, n_feat, n_classes, hidden=64, latent=None, drop=0.2, recon_weight=0.1, noise=0.05):
        super().__init__()
        latent = latent or max(4, n_feat // 2)
        self.latent_dim, self.recon_weight, self.noise = latent, recon_weight, noise
        self.encoder = nn.Sequential(nn.Linear(n_feat, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                                     nn.Linear(hidden, latent), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                                     nn.Linear(hidden, n_feat))
        self.classifier = nn.Sequential(nn.Linear(latent, 32), nn.BatchNorm1d(32), nn.ReLU(),
                                        nn.Dropout(drop), nn.Linear(32, n_classes))
    def forward(self, x):
        z = self.encoder(x)
        if self.training:
            self._aux = self.recon_weight * F.mse_loss(self.decoder(z), x)
        else:
            self._aux = None
        return self.classifier(z)
    def pretrain(self, X, epochs=60, lr=1e-3, bs=64):
        """Unsupervised stage: minimise the reconstruction error. Returns the loss per epoch."""
        params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-5)
        hist, n = [], X.size(0)
        for _ in range(epochs):
            self.train(); perm = torch.randperm(n, device=X.device); tot = 0.0; cnt = 0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                if len(idx) < 2: continue
                xb = X[idx]
                loss = F.mse_loss(self.decoder(self.encoder(xb + self.noise * torch.randn_like(xb))), xb)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                tot += loss.item() * len(idx); cnt += len(idx)
            hist.append(tot / max(cnt, 1))
        return hist
    def encode(self, x):
        return self.encoder(x)


# ---------------------------------------------------------------- 6. 1D-CNN
class CNN1D(TabModule):
    """The feature vector is treated as a 1-D signal (1 channel x n_features)."""
    def __init__(self, n_feat, n_classes, channels=(32, 64), k=3, drop=0.3):
        super().__init__()
        c1, c2 = channels
        self.features = nn.Sequential(
            nn.Conv1d(1, c1, k, padding=k // 2), nn.BatchNorm1d(c1), nn.ReLU(),
            nn.Conv1d(c1, c2, k, padding=k // 2), nn.BatchNorm1d(c2), nn.ReLU(),
            nn.MaxPool1d(2, ceil_mode=True), nn.Dropout(drop))
        flat = c2 * math.ceil(n_feat / 2)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(flat, 64), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(64, n_classes))
    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))


# ---------------------------------------------------------------- registry
MODEL_ORDER = ["ANN (MLP)", "TabNet", "FT-Transformer", "NODE", "Autoencoder + MLP", "1D-CNN"]
ABBR = {"ANN (MLP)": "MLP", "TabNet": "TabNet", "FT-Transformer": "FT-T",
        "NODE": "NODE", "Autoencoder + MLP": "AE-MLP", "1D-CNN": "1D-CNN"}
ARCH = {
    "ANN (MLP)":         lambda n, k: MLP(n, k),
    "TabNet":            lambda n, k: TabNet(n, k),
    "FT-Transformer":    lambda n, k: FTTransformer(n, k),
    "NODE":              lambda n, k: NODE(n, k),
    "Autoencoder + MLP": lambda n, k: AEMLP(n, k),
    "1D-CNN":            lambda n, k: CNN1D(n, k),
}

