import torch
import torch.nn as nn


class ClippedReLU(nn.Module):
    def forward(self, x):
        return torch.clamp(x, 0.0, 1.0)


class ChessNNUE(nn.Module):
    def __init__(self, feature_dim=909, hidden1=1792, hidden2=544, policy_dim=64):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.policy_dim = policy_dim
        self.input_layer = nn.Linear(feature_dim, hidden1)
        self.hidden_layer = nn.Linear(hidden1, hidden2)
        self.residual_layer = nn.Linear(hidden2, hidden2)
        self.output_layer = nn.Linear(hidden2, 1)
        self.aux_layer = nn.Linear(hidden2, 128)
        self.aux_head = nn.Linear(128, 6)
        self.policy_layer = nn.Linear(hidden2, policy_dim)
        self.policy_from = nn.Linear(policy_dim, 64)
        self.policy_to = nn.Linear(policy_dim, 64)
        self.act = ClippedReLU()
        self._init_weights()

    def _init_weights(self):
        for layer in (self.input_layer, self.hidden_layer, self.residual_layer, self.output_layer, self.aux_layer, self.aux_head, self.policy_layer, self.policy_from, self.policy_to):
            nn.init.kaiming_uniform_(layer.weight, a=1.0)
            nn.init.zeros_(layer.bias)

    def encode(self, x):
        x = self.act(self.input_layer(x))
        x = self.act(self.hidden_layer(x))
        r = self.act(self.residual_layer(x))
        return self.act(x + r)

    def forward(self, x, return_aux=False, return_policy=False):
        h = self.encode(x)
        value = torch.tanh(self.output_layer(h)).squeeze(-1)
        aux = self.aux_head(self.act(self.aux_layer(h)))
        policy_latent = self.act(self.policy_layer(h))
        policy_from = self.policy_from(policy_latent)
        policy_to = self.policy_to(policy_latent)
        if return_aux:
            return value, aux, policy_from, policy_to
        if return_policy:
            return value, policy_from, policy_to
        return value

    def policy_logits(self, x):
        h = self.encode(x)
        policy_latent = self.act(self.policy_layer(h))
        pf = self.policy_from(policy_latent)
        pt = self.policy_to(policy_latent)
        return pf.unsqueeze(2) + pt.unsqueeze(1)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class StrongChessNNUE5M(nn.Module):
    def __init__(self, feature_dim=909, hidden1=3519, hidden2=444, policy_dim=64):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.policy_dim = policy_dim
        self.input_layer = nn.Linear(feature_dim, hidden1)
        self.hidden_layer = nn.Linear(hidden1, hidden2)
        self.residual_layer = nn.Linear(hidden2, hidden2)
        self.output_layer = nn.Linear(hidden2, 1)
        self.policy_layer = nn.Linear(hidden2, policy_dim)
        self.policy_from = nn.Linear(policy_dim, 64)
        self.policy_to = nn.Linear(policy_dim, 64)
        self.act = ClippedReLU()
        self._init_weights()

    def _init_weights(self):
        for layer in (self.input_layer, self.hidden_layer, self.residual_layer, self.output_layer, self.policy_layer, self.policy_from, self.policy_to):
            nn.init.kaiming_uniform_(layer.weight, a=1.0)
            nn.init.zeros_(layer.bias)

    def encode(self, x):
        x = self.act(self.input_layer(x))
        x = self.act(self.hidden_layer(x))
        r = self.act(self.residual_layer(x))
        return self.act(x + r)

    def forward(self, x, return_policy=False):
        h = self.encode(x)
        value = torch.tanh(self.output_layer(h)).squeeze(-1)
        if not return_policy:
            return value
        policy_latent = self.act(self.policy_layer(h))
        policy_from = self.policy_from(policy_latent)
        policy_to = self.policy_to(policy_latent)
        return value, policy_from, policy_to

    def policy_logits(self, x):
        h = self.encode(x)
        policy_latent = self.act(self.policy_layer(h))
        pf = self.policy_from(policy_latent)
        pt = self.policy_to(policy_latent)
        return pf.unsqueeze(2) + pt.unsqueeze(1)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class StrongChessNNUE3M(nn.Module):
    def __init__(self, feature_dim=909, hidden1=1700, hidden2=460, policy_dim=64):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.policy_dim = policy_dim
        self.input_layer = nn.Linear(feature_dim, hidden1)
        self.hidden_layer = nn.Linear(hidden1, hidden2)
        self.residual_layer = nn.Linear(hidden2, hidden2)
        self.residual_layer2 = nn.Linear(hidden2, hidden2)
        self.residual_layer3 = nn.Linear(hidden2, hidden2)
        self.output_layer = nn.Linear(hidden2, 1)
        self.policy_layer = nn.Linear(hidden2, policy_dim)
        self.policy_from = nn.Linear(policy_dim, 64)
        self.policy_to = nn.Linear(policy_dim, 64)
        self.act = ClippedReLU()
        self._init_weights()

    def _init_weights(self):
        for layer in (self.input_layer, self.hidden_layer, self.residual_layer, self.residual_layer2, self.residual_layer3, self.output_layer, self.policy_layer, self.policy_from, self.policy_to):
            nn.init.kaiming_uniform_(layer.weight, a=1.0)
            nn.init.zeros_(layer.bias)

    def encode(self, x):
        h = self.act(self.input_layer(x))
        h = self.act(self.hidden_layer(h))
        h = self.act(h + self.act(self.residual_layer(h)))
        h = self.act(h + self.act(self.residual_layer2(h)))
        h = self.act(h + self.act(self.residual_layer3(h)))
        return h

    def forward(self, x, return_policy=False):
        h = self.encode(x)
        value = torch.tanh(self.output_layer(h)).squeeze(-1)
        if not return_policy:
            return value
        policy_latent = self.act(self.policy_layer(h))
        policy_from = self.policy_from(policy_latent)
        policy_to = self.policy_to(policy_latent)
        return value, policy_from, policy_to

    def policy_logits(self, x):
        h = self.encode(x)
        policy_latent = self.act(self.policy_layer(h))
        pf = self.policy_from(policy_latent)
        pt = self.policy_to(policy_latent)
        return pf.unsqueeze(2) + pt.unsqueeze(1)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class MasterChessNNUE(nn.Module):
    """v4 Master Turbo: v8-grade depth + extra residual + tactical aux head."""

    def __init__(self, feature_dim=909, hidden1=1700, hidden2=460, policy_dim=64):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.policy_dim = policy_dim
        self.input_layer = nn.Linear(feature_dim, hidden1)
        self.hidden_layer = nn.Linear(hidden1, hidden2)
        self.residual_layer = nn.Linear(hidden2, hidden2)
        self.residual_layer2 = nn.Linear(hidden2, hidden2)
        self.residual_layer3 = nn.Linear(hidden2, hidden2)
        self.residual_layer4 = nn.Linear(hidden2, hidden2)
        self.output_layer = nn.Linear(hidden2, 1)
        self.aux_layer = nn.Linear(hidden2, 128)
        self.aux_head = nn.Linear(128, 6)
        self.policy_layer = nn.Linear(hidden2, policy_dim)
        self.policy_from = nn.Linear(policy_dim, 64)
        self.policy_to = nn.Linear(policy_dim, 64)
        self.act = ClippedReLU()
        self._init_weights()

    def _init_weights(self):
        for layer in (
            self.input_layer, self.hidden_layer,
            self.residual_layer, self.residual_layer2, self.residual_layer3, self.residual_layer4,
            self.output_layer, self.aux_layer, self.aux_head,
            self.policy_layer, self.policy_from, self.policy_to,
        ):
            nn.init.kaiming_uniform_(layer.weight, a=1.0)
            nn.init.zeros_(layer.bias)

    def encode(self, x):
        h = self.act(self.input_layer(x))
        h = self.act(self.hidden_layer(h))
        h = self.act(h + self.act(self.residual_layer(h)))
        h = self.act(h + self.act(self.residual_layer2(h)))
        h = self.act(h + self.act(self.residual_layer3(h)))
        h = self.act(h + self.act(self.residual_layer4(h)))
        return h

    def forward(self, x, return_aux=False):
        h = self.encode(x)
        value = torch.tanh(self.output_layer(h)).squeeze(-1)
        aux = self.aux_head(self.act(self.aux_layer(h)))
        policy_latent = self.act(self.policy_layer(h))
        policy_from = self.policy_from(policy_latent)
        policy_to = self.policy_to(policy_latent)
        if return_aux:
            return value, aux, policy_from, policy_to
        return value

    def policy_logits(self, x):
        h = self.encode(x)
        policy_latent = self.act(self.policy_layer(h))
        pf = self.policy_from(policy_latent)
        pt = self.policy_to(policy_latent)
        return pf.unsqueeze(2) + pt.unsqueeze(1)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# V10 GENERATION (~10M): scalable model family.
#
# Audit of V8 (3,003,925 params, measured from checkpoint tensors):
#   input_layer      1,547,000  (51.5%)  STM position encoding -> representation
#   hidden_layer       782,460  (26.0%)  shared representation
#   3x residual        634,980  (21.1%)  depth
#   value head             461  ( 0.0%)  scalar output (capacity via hidden2)
#   policy heads        37,824  ( 1.3%)  policy_layer 29,504 + from/to 8,320
#
# Bottleneck found: policy is only ~1.3% of capacity while arena strength
# is policy-driven (value improvements alone did not convert to wins).
# V10 therefore scales representation (hidden1 1700->3400, hidden2 460->1024)
# AND policy (policy_dim 64->256, ~7.8x more policy params), keeps the proven
# residual topology + STM/legal-mask pipeline, and adds NO aux-head bloat.
#
# Layer names are intentionally IDENTICAL to StrongChessNNUE3M so the
# FastNNUEEvaluator numba fast path ("strong3" kind) works unchanged for any
# (hidden1, hidden2, policy_dim) combination -- critical for a 10M net on CPU.
# Larger configs (20M/50M/100M) stay in the same 3-residual-block family for
# the same reason; 500M+ would need an evaluator extension first.
# ---------------------------------------------------------------------------

# Parametrized generation config (§5 of the V10 prompt): one framework for
# 10M -> 20M -> 50M -> 100M -> (500M/1B need evaluator extension).
GEN_MODEL_CONFIGS = {
    # Measured parameter counts (num_parameters()):
    #   10M  = 10,021,745 (+0.22%)
    #   20M  = 19,955,057 (-0.22%)
    #   35M  = 34,707,221 (-0.84%)
    #   50M  = 49,851,497 (-0.30%)
    #   75M  = 74,876,189 (-0.17%)
    #   100M = 99,554,321 (-0.45%)
    # Every class is within +-2% of nominal (training/version_policy.py).
    "10M": {"feature_dim": 909, "hidden1": 3400, "hidden2": 1024,
            "policy_dim": 256, "value_dim": 1, "num_residual_blocks": 3,
            "num_heads": 0, "family": "gen-v10"},
    "20M": {"feature_dim": 909, "hidden1": 5000, "hidden2": 1536,
            "policy_dim": 384, "value_dim": 1, "num_residual_blocks": 3,
            "num_heads": 0, "family": "gen-v10"},
    "35M": {"feature_dim": 909, "hidden1": 6800, "hidden2": 2100,
            "policy_dim": 448, "value_dim": 1, "num_residual_blocks": 3,
            "num_heads": 0, "family": "gen-v10"},
    "50M": {"feature_dim": 909, "hidden1": 8300, "hidden2": 2560,
            "policy_dim": 512, "value_dim": 1, "num_residual_blocks": 3,
            "num_heads": 0, "family": "gen-v10"},
    "75M": {"feature_dim": 909, "hidden1": 9500, "hidden2": 3300,
            "policy_dim": 640, "value_dim": 1, "num_residual_blocks": 3,
            "num_heads": 0, "family": "gen-v10"},
    "100M": {"feature_dim": 909, "hidden1": 11000, "hidden2": 3840,
             "policy_dim": 768, "value_dim": 1, "num_residual_blocks": 3,
             "num_heads": 0, "family": "gen-v10"},
    # 150M: scaler-found (h1=13000, h2=4864, pd=768) = 149,896,561 (-0.07%)
    # 250M: scaler-found (h1=20000, h2=6000, pd=640) = 250,152,689 (+0.06%)
    # 500M BLOCKED until reports/scale_250m_decision.json recommends it.
    "150M": {"feature_dim": 909, "hidden1": 13000, "hidden2": 4864,
             "policy_dim": 768, "value_dim": 1, "num_residual_blocks": 3,
             "num_heads": 0, "family": "gen-v10"},
    "250M": {"feature_dim": 909, "hidden1": 20000, "hidden2": 6000,
             "policy_dim": 640, "value_dim": 1, "num_residual_blocks": 3,
             "num_heads": 0, "family": "gen-v10"},
    # ---- V11 experimental candidates (~20M, all within +-2% nominal) ----
    # A: wider V10 (minimal change baseline, §6).
    # B: deeper trunk (4 residual blocks, needs deep4 evaluator kernel).
    # C: heads variant (bigger policy + value tower + experimental heads
    #    under NEW keys only; numba path ignores them).
    # D: rebalanced widths (less input-heavy, more residual-heavy).
    "20M-deep4": {"feature_dim": 909, "hidden1": 5200, "hidden2": 1350,
                  "policy_dim": 384, "value_dim": 1,
                  "num_residual_blocks": 4, "num_heads": 0,
                  "family": "gen-v11-a"},
    "20M-heads": {"feature_dim": 909, "hidden1": 4300, "hidden2": 1536,
                  "policy_dim": 512, "value_dim": 1,
                  "num_residual_blocks": 3, "num_heads": 0,
                  "family": "gen-v11-a", "extra_heads": True,
                  "value_tower": 256, "opp_head": 256, "threat_head": 128,
                  "conv_head": 128, "unc_head": 64},
    "20M-eff": {"feature_dim": 909, "hidden1": 4800, "hidden2": 1550,
                "policy_dim": 512, "value_dim": 1,
                "num_residual_blocks": 3, "num_heads": 0,
                "family": "gen-v10"},
}

V10_MODEL_CONFIG = GEN_MODEL_CONFIGS["10M"]


class GenChessNNUE(nn.Module):
    """Scalable generation model (V10 family).

    Same proven topology as StrongChessNNUE3M (kept deliberately for the
    numba fast path), parametrized by model_config so future generations
    reuse this exact class. Only num_residual_blocks == 3 is supported
    while the fast evaluator has a 3-block kernel.
    """

    def __init__(self, feature_dim=909, hidden1=3400, hidden2=1024,
                 policy_dim=256, value_dim=1, num_residual_blocks=3,
                 num_heads=0):
        super().__init__()
        if int(num_residual_blocks) != 3:
            raise ValueError(
                "GenChessNNUE currently supports exactly 3 residual blocks "
                f"(fast-evaluator kernel), got {num_residual_blocks}")
        self.feature_dim = feature_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.policy_dim = policy_dim
        self.value_dim = value_dim
        self.num_residual_blocks = 3
        self.num_heads = num_heads
        self.model_config = {
            "feature_dim": feature_dim, "hidden1": hidden1,
            "hidden2": hidden2, "policy_dim": policy_dim,
            "value_dim": value_dim, "num_residual_blocks": 3,
            "num_heads": num_heads, "family": "gen-v10",
        }
        self.input_layer = nn.Linear(feature_dim, hidden1)
        self.hidden_layer = nn.Linear(hidden1, hidden2)
        self.residual_layer = nn.Linear(hidden2, hidden2)
        self.residual_layer2 = nn.Linear(hidden2, hidden2)
        self.residual_layer3 = nn.Linear(hidden2, hidden2)
        self.output_layer = nn.Linear(hidden2, 1)
        self.policy_layer = nn.Linear(hidden2, policy_dim)
        self.policy_from = nn.Linear(policy_dim, 64)
        self.policy_to = nn.Linear(policy_dim, 64)
        self.act = ClippedReLU()
        self._init_weights()

    def _init_weights(self):
        for layer in (self.input_layer, self.hidden_layer,
                      self.residual_layer, self.residual_layer2,
                      self.residual_layer3, self.output_layer,
                      self.policy_layer, self.policy_from, self.policy_to):
            nn.init.kaiming_uniform_(layer.weight, a=1.0)
            nn.init.zeros_(layer.bias)

    def encode(self, x):
        h = self.act(self.input_layer(x))
        h = self.act(self.hidden_layer(h))
        h = self.act(h + self.act(self.residual_layer(h)))
        h = self.act(h + self.act(self.residual_layer2(h)))
        h = self.act(h + self.act(self.residual_layer3(h)))
        return h

    def forward(self, x, return_policy=False):
        h = self.encode(x)
        value = torch.tanh(self.output_layer(h)).squeeze(-1)
        if not return_policy:
            return value
        policy_latent = self.act(self.policy_layer(h))
        policy_from = self.policy_from(policy_latent)
        policy_to = self.policy_to(policy_latent)
        return value, policy_from, policy_to

    def policy_logits(self, x):
        h = self.encode(x)
        policy_latent = self.act(self.policy_layer(h))
        pf = self.policy_from(policy_latent)
        pt = self.policy_to(policy_latent)
        return pf.unsqueeze(2) + pt.unsqueeze(1)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class GenChessNNUEv11(nn.Module):
    """V11 architecture revision ``gen-v11-a`` (EXPERIMENTAL, §155-161).

    Same proven topology as GenChessNNUE, plus OPT-IN extensions:
      * optional 4th residual block (needs the deep4 evaluator kernel;
        zero-initialized so it starts as an exact identity);
      * optional experimental heads under NEW keys only
        (value_tower, opp_from/opp_to, threat_head, conv_head, unc_head).
        The numba fast path ignores unknown keys, so CPU inference keeps
        working; the torch path serves the heads.

    With no extensions enabled this class is numerically identical to
    GenChessNNUE (same keys, same order of ops).
    """

    def __init__(self, feature_dim=909, hidden1=5000, hidden2=1536,
                 policy_dim=384, value_dim=1, num_residual_blocks=3,
                 num_heads=0, extra_heads=False, value_tower=0,
                 opp_head=0, threat_head=0, conv_head=0, unc_head=0):
        super().__init__()
        if int(num_residual_blocks) not in (3, 4):
            raise ValueError(
                "GenChessNNUEv11 supports 3 or 4 residual blocks, got "
                f"{num_residual_blocks}")
        self.feature_dim = feature_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.policy_dim = policy_dim
        self.value_dim = value_dim
        self.num_residual_blocks = int(num_residual_blocks)
        self.num_heads = num_heads
        self.extra_heads = bool(extra_heads)
        family = ("gen-v11-a" if self.num_residual_blocks == 4
                  or extra_heads else "gen-v10")
        self.model_config = {
            "feature_dim": feature_dim, "hidden1": hidden1,
            "hidden2": hidden2, "policy_dim": policy_dim,
            "value_dim": value_dim,
            "num_residual_blocks": self.num_residual_blocks,
            "num_heads": num_heads, "family": family,
            "extra_heads": self.extra_heads,
        }
        self.input_layer = nn.Linear(feature_dim, hidden1)
        self.hidden_layer = nn.Linear(hidden1, hidden2)
        self.residual_layer = nn.Linear(hidden2, hidden2)
        self.residual_layer2 = nn.Linear(hidden2, hidden2)
        self.residual_layer3 = nn.Linear(hidden2, hidden2)
        if self.num_residual_blocks == 4:
            self.residual_layer4 = nn.Linear(hidden2, hidden2)
        self.output_layer = nn.Linear(hidden2, 1)
        self.policy_layer = nn.Linear(hidden2, policy_dim)
        self.policy_from = nn.Linear(policy_dim, 64)
        self.policy_to = nn.Linear(policy_dim, 64)
        if extra_heads:
            vt, oh, th, ch, uh = (int(value_tower or 256),
                                  int(opp_head or 256),
                                  int(threat_head or 128),
                                  int(conv_head or 128),
                                  int(unc_head or 64))
            self.value_tower = nn.Linear(hidden2, vt)
            self.value_head = nn.Linear(vt, 1)
            self.opp_layer = nn.Linear(hidden2, oh)
            self.opp_from = nn.Linear(oh, 64)
            self.opp_to = nn.Linear(oh, 64)
            self.threat_layer = nn.Linear(hidden2, th)
            self.threat_head = nn.Linear(th, 1)
            self.conv_layer = nn.Linear(hidden2, ch)
            self.conv_head = nn.Linear(ch, 1)
            self.unc_layer = nn.Linear(hidden2, uh)
            self.unc_head = nn.Linear(uh, 1)
            self.model_config.update({
                "value_tower": vt, "opp_head": oh, "threat_head": th,
                "conv_head": ch, "unc_head": uh})
        self.act = ClippedReLU()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=1.0)
                nn.init.zeros_(m.bias)

    def encode(self, x):
        h = self.act(self.input_layer(x))
        h = self.act(self.hidden_layer(h))
        h = self.act(h + self.act(self.residual_layer(h)))
        h = self.act(h + self.act(self.residual_layer2(h)))
        h = self.act(h + self.act(self.residual_layer3(h)))
        if self.num_residual_blocks == 4:
            h = self.act(h + self.act(self.residual_layer4(h)))
        return h

    def forward(self, x, return_policy=False, return_heads=False):
        h = self.encode(x)
        value = torch.tanh(self.output_layer(h)).squeeze(-1)
        if not return_policy and not return_heads:
            return value
        policy_latent = self.act(self.policy_layer(h))
        policy_from = self.policy_from(policy_latent)
        policy_to = self.policy_to(policy_latent)
        if not return_heads or not self.extra_heads:
            if return_policy:
                return value, policy_from, policy_to
            return value
        heads = {}
        vt = torch.tanh(self.value_head(self.act(self.value_tower(h)))
                        ).squeeze(-1)
        heads["value_tower"] = vt
        ol = self.act(self.opp_layer(h))
        heads["opp_from"] = self.opp_from(ol)
        heads["opp_to"] = self.opp_to(ol)
        heads["threat"] = torch.tanh(self.threat_head(
            self.act(self.threat_layer(h)))).squeeze(-1)
        heads["conversion"] = torch.sigmoid(self.conv_head(
            self.act(self.conv_layer(h)))).squeeze(-1)
        # uncertainty: predicted |value - teacher| in [0,1] via sigmoid
        heads["uncertainty"] = torch.sigmoid(self.unc_head(
            self.act(self.unc_layer(h)))).squeeze(-1)
        if return_policy:
            return value, policy_from, policy_to, heads
        return value, heads

    def policy_logits(self, x):
        h = self.encode(x)
        policy_latent = self.act(self.policy_layer(h))
        pf = self.policy_from(policy_latent)
        pt = self.policy_to(policy_latent)
        return pf.unsqueeze(2) + pt.unsqueeze(1)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def model_forward_flops(cfg) -> int:
    """ESTIMATED MAC-based FLOPs per forward pass (§70): 2 per MAC over
    the dense trunk + heads. Labeled ESTIMATED, not measured."""
    f, h1, h2, pd = (cfg["feature_dim"], cfg["hidden1"],
                     cfg["hidden2"], cfg["policy_dim"])
    macs = f * h1 + h1 * h2 + 3 * h2 * h2 + h2 * 1
    macs += h2 * pd + 2 * pd * 64
    nb = int(cfg.get("num_residual_blocks", 3))
    if nb > 3:
        macs += (nb - 3) * h2 * h2
    if cfg.get("extra_heads"):
        vt = int(cfg.get("value_tower", 256))
        oh = int(cfg.get("opp_head", 256))
        th = int(cfg.get("threat_head", 128))
        ch = int(cfg.get("conv_head", 128))
        uh = int(cfg.get("unc_head", 64))
        macs += h2 * vt + vt * 1
        macs += h2 * oh + 2 * oh * 64
        macs += h2 * th + th * 1 + h2 * ch + ch * 1 + h2 * uh + uh * 1
    return 2 * macs


def build_gen_model(config_name="10M", device="cpu", **overrides):
    """Build a generation model from GEN_MODEL_CONFIGS (scalable to 100M)."""
    if isinstance(config_name, dict):
        cfg = dict(config_name)
    else:
        if config_name not in GEN_MODEL_CONFIGS:
            raise KeyError(f"unknown gen config {config_name!r}; "
                           f"available: {sorted(GEN_MODEL_CONFIGS)}")
        cfg = dict(GEN_MODEL_CONFIGS[config_name])
    cfg.update(overrides)
    if str(cfg.get("family", "")) == "gen-v11-a" or \
            int(cfg.get("num_residual_blocks", 3)) == 4 or \
            bool(cfg.get("extra_heads", False)):
        model = GenChessNNUEv11(
            feature_dim=cfg["feature_dim"], hidden1=cfg["hidden1"],
            hidden2=cfg["hidden2"], policy_dim=cfg["policy_dim"],
            value_dim=cfg.get("value_dim", 1),
            num_residual_blocks=cfg.get("num_residual_blocks", 3),
            num_heads=cfg.get("num_heads", 0),
            extra_heads=bool(cfg.get("extra_heads", False)),
            value_tower=int(cfg.get("value_tower", 256)),
            opp_head=int(cfg.get("opp_head", 256)),
            threat_head=int(cfg.get("threat_head", 128)),
            conv_head=int(cfg.get("conv_head", 128)),
            unc_head=int(cfg.get("unc_head", 64)))
    else:
        model = GenChessNNUE(
            feature_dim=cfg["feature_dim"], hidden1=cfg["hidden1"],
            hidden2=cfg["hidden2"], policy_dim=cfg["policy_dim"],
            value_dim=cfg.get("value_dim", 1),
            num_residual_blocks=cfg.get("num_residual_blocks", 3),
            num_heads=cfg.get("num_heads", 0))
    return model.to(device)


def build_v10_model(device="cpu", **overrides):
    """V10 flagship (~10M). Shortcut for build_gen_model('10M')."""
    return build_gen_model("10M", device=device, **overrides)


# Compatibility registry used by older tournament/UI code.
MODEL_PRESETS = {
    "1M": {"model_size": 1000000, "cautious": False},
    "3M": {"model_size": 3000000, "cautious": False},
    "5M": {"model_size": 5000000, "cautious": False},
}

def build_model(feature_dim=909, hidden1=1792, hidden2=544, policy_dim=64, device="cpu"):
    model = ChessNNUE(feature_dim, hidden1, hidden2, policy_dim)
    return model.to(device)


def build_strong_5m_model(feature_dim=909, hidden1=3519, hidden2=444, policy_dim=64, device="cpu"):
    model = StrongChessNNUE5M(feature_dim, hidden1, hidden2, policy_dim)
    return model.to(device)


def build_strong_3m_model(feature_dim=909, hidden1=1700, hidden2=460, policy_dim=64, device="cpu"):
    model = StrongChessNNUE3M(feature_dim, hidden1, hidden2, policy_dim)
    return model.to(device)


def build_master_model(feature_dim=909, hidden1=1700, hidden2=460, policy_dim=64, device="cpu"):
    model = MasterChessNNUE(feature_dim, hidden1, hidden2, policy_dim)
    return model.to(device)


def build_model_from_size(model_size, device="cpu", **kwargs):
    from config import resolve_model_dims
    dims = resolve_model_dims(model_size)
    rounded = int(round(model_size))
    if rounded >= 5000000:
        return build_strong_5m_model(device=device, **{k: v for k, v in dims.items() if k in {"feature_dim", "hidden1", "hidden2", "policy_dim"}})
    if rounded >= 2500000:
        return build_strong_3m_model(device=device, **{k: v for k, v in dims.items() if k in {"feature_dim", "hidden1", "hidden2", "policy_dim"}})
    return build_model(device=device, **dims)
