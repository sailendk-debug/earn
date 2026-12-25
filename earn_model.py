"""EARN: Earned-Trust Anchored Residual Network for multi-modal stock prediction.

Price makes a base forecast. News and chart may only CORRECT it, using the part of
their embedding that price does not already explain ("surprise"), and only as far as
their own realised track record allows ("earned trust").

Text input is a pre-computed, frozen FinBERT day embedding (mean of headline [CLS]).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

AUX = ("text", "chart")                     # correcting modalities


class PriceEncoder(nn.Module):
    def __init__(self, n_feat, d, hidden=128, p=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, 2, batch_first=True, dropout=p)
        self.proj = nn.Sequential(nn.Linear(hidden, d), nn.LayerNorm(d))

    def forward(self, x):                   # (B, L, F)
        return self.proj(self.lstm(x)[0][:, -1])


class ChartEncoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        ch, layers = [1, 32, 64, 128], []
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv2d(a, b, (5, 3), padding=(2, 1)), nn.BatchNorm2d(b),
                       nn.LeakyReLU(), nn.MaxPool2d((2, 1))]
        self.cnn = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((4, 5)), nn.Flatten())
        self.proj = nn.Sequential(nn.Linear(128 * 20, d), nn.LayerNorm(d))

    def forward(self, x):                   # (B, 1, 64, 60)
        return self.proj(self.cnn(x))


class TrustModulator(nn.Module):
    """Turns the earned coefficient into today's trust:
    trust = mu * coef * 2*sigmoid(c * surprise_size + w'context).  Starts at mu * coef.
    coef comes from TrackRecord, so trust can never fall when the record improves."""
    def __init__(self, n_ctx):
        super().__init__()
        self.c = nn.Parameter(torch.tensor(0.0))
        self.w = nn.Parameter(torch.zeros(n_ctx))

    def forward(self, coef, size, ctx, mu):
        return mu * coef * 2 * torch.sigmoid(self.c * size + ctx @ self.w)


class EARN(nn.Module):
    def __init__(self, n_feat, n_ctx=3, d=128, text_dim=768, bound=1.0, p=0.2):
        super().__init__()
        self.bound = bound
        self.price = PriceEncoder(n_feat, d, p=p)
        self.text = nn.Sequential(nn.Linear(text_dim, d), nn.LayerNorm(d))
        self.chart = ChartEncoder(d)
        self.anchor = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Dropout(p), nn.Linear(64, 1))
        self.expect = nn.ModuleDict({m: nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)) for m in AUX})
        self.correct = nn.ModuleDict({m: nn.Sequential(nn.Dropout(p), nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1)) for m in AUX})
        self.trust = nn.ModuleDict({m: TrustModulator(n_ctx) for m in AUX})

    def forward(self, price, text, chart, mu_text, ctx, record):
        """record: (B, 2) earned coefficients (>= 0) from TrackRecord.read(); columns follow AUX."""
        hp = self.price(price)
        mu = {"text": mu_text, "chart": torch.ones_like(mu_text)}
        h = {"text": self.text(torch.where(mu_text[:, None] > 0, text, torch.zeros_like(text))),
             "chart": self.chart(chart)}
        base = self.anchor(hp).squeeze(-1)
        logit, delta, trust, sizes, l_exp = base, {}, {}, {}, base.new_zeros(())
        for j, m in enumerate(AUX):
            exp = self.expect[m](hp.detach())
            err = ((h[m].detach() - exp) ** 2).mean(-1)
            l_exp = l_exp + (err * mu[m]).sum() / mu[m].sum().clamp(min=1)
            surprise = h[m] - exp.detach()
            size = sizes[m] = torch.log1p((surprise ** 2).mean(-1)).detach()
            delta[m] = self.bound * torch.tanh(self.correct[m](surprise).squeeze(-1))
            trust[m] = self.trust[m](record[:, j], size, ctx, mu[m])
            logit = logit + trust[m] * delta[m]
        return dict(logit=logit, base=base, delta=delta, trust=trust, size=sizes, mu=mu, loss_expect=l_exp,
                    contribution={"price": base, **{m: trust[m] * delta[m] for m in AUX}})


class TrackRecord:
    """How far each modality's correction has EARNED the right to move the price forecast.

    For the correction delta and price-only probability p0, the coefficient kappa that best
    scales delta is estimated by one Newton step from kappa = 0 with exponential forgetting:
        score  = sum decay * (y - p0) * delta
        fisher = sum decay * p0 * (1 - p0) * delta^2
        market = (prior * 1 + score_mkt) / (prior + fisher_mkt)
        stock  = (shrink * market + score_i) / (shrink + fisher_i),  clipped to [0, kmax]
    kappa = 0: ignore the source; 1: use it as trained; > 1: it is working better than usual.
    Uses ungated corrections, so a distrusted source can win trust back.
    Call update() only with predictions whose outcome is already known.

    joint=True (ablation) estimates both sources together, using the cross term
    sum decay * p0 * (1 - p0) * delta_text * delta_chart, so shared evidence is not counted
    twice. Without overlap it equals the formula above. Trust is then no longer guaranteed
    to be monotone in a source's own record (Proposition 4 covers joint=False only).
    """
    def __init__(self, n_stocks, half_life=20, prior=20.0, shrink=50.0, kmax=3.0, joint=False):
        self.g = 0.5 ** (1 / half_life); self.prior, self.k, self.kmax = prior, shrink, kmax
        self.s = torch.zeros(n_stocks, 2); self.f = torch.zeros(n_stocks, 2)
        self.joint = joint; self.x = torch.zeros(n_stocks)      # cross term, used only if joint

    def read(self, ids):
        if self.joint:
            info = lambda f, x: torch.stack([f[..., 0], x, x, f[..., 1]], -1).reshape(*f.shape[:-1], 2, 2)
            eye = torch.eye(2)
            market = torch.linalg.solve(self.prior * eye + info(self.f.sum(0), self.x.sum()), self.prior + self.s.sum(0))
            rhs = (self.k * market + self.s[ids]).unsqueeze(-1)
            return torch.linalg.solve(self.k * eye + info(self.f[ids], self.x[ids]), rhs).squeeze(-1).clamp(0, self.kmax)
        market = (self.prior + self.s.sum(0)) / (self.prior + self.f.sum(0))
        return ((self.k * market + self.s[ids]) / (self.k + self.f[ids])).clamp(0, self.kmax)

    @torch.no_grad()
    def update(self, ids, base, delta, mu, y):
        p0 = torch.sigmoid(base)[:, None]
        d = torch.stack([delta[m] * mu[m] for m in AUX], 1)
        self.s *= self.g; self.f *= self.g
        self.s[ids] += (y[:, None] - p0) * d
        self.f[ids] += p0 * (1 - p0) * d ** 2
        self.x *= self.g; self.x[ids] += (p0 * (1 - p0))[:, 0] * d[:, 0] * d[:, 1]


def stage1_loss(out, y, lam=0.1):
    """Train encoders, anchor and corrections. Trust is NOT trained here."""
    b = F.binary_cross_entropy_with_logits
    loss = b(out["base"], y) + lam * out["loss_expect"]
    for m in AUX:
        per = b(out["base"].detach() + out["delta"][m], y, reduction="none")
        loss = loss + (per * out["mu"][m]).sum() / out["mu"][m].sum().clamp(min=1)
    return loss


def stage2_parameters(model):
    """Freeze everything else; fit only the trust modulators, in date order, on a LATER
    block. Choose half_life and prior for TrackRecord on the same block by log loss."""
    for p in model.parameters(): p.requires_grad_(False)
    ps = list(model.trust.parameters())
    for p in ps: p.requires_grad_(True)
    return ps
