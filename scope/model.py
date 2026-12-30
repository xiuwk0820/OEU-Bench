"""SCOPE multi-horizon prediction and state-conditioned logit correction."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .encoder import Encoder

HORIZONS = (1, 3, 5)


class SCOPE(nn.Module):
    def __init__(self, mode='forecast'):
        super().__init__()
        if mode not in ('forecast', 'copy', 'current'):
            raise ValueError('mode must be forecast, copy or current')
        self.mode = mode
        self.encoder = Encoder(angular=False)
        self.input_norm = nn.LayerNorm(512)
        self.position = nn.Parameter(torch.randn(1, 32, 512) * .01)
        self.horizon = nn.Parameter(torch.randn(1, 3, 512) * .01)
        block = nn.TransformerEncoderLayer(512, 8, 2048, dropout=0., activation='gelu',
                                           batch_first=True, norm_first=True)
        self.predictor = nn.TransformerEncoder(block, 4, norm=nn.LayerNorm(512),
                                               enable_nested_tensor=False)
        self.predict_delta = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 512))
        # Near the persistence forecast initially, but never a dead zero Jacobian.
        nn.init.normal_(self.predict_delta[-1].weight, std=.001)
        nn.init.zeros_(self.predict_delta[-1].bias)
        self.diff_project = nn.Linear(512, 32)
        # Modulate predictive evidence with the current semantic state.
        # A zero-initialized final layer gives gate=1 at initialization.
        self.context_gate = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 128),
                                          nn.GELU(), nn.Linear(128, 105))
        nn.init.zeros_(self.context_gate[-1].weight)
        nn.init.zeros_(self.context_gate[-1].bias)
        # The evidence head sees only prediction-versus-observation features.
        # In particular it cannot simply re-read the frozen base logit/state.
        self.compare = nn.Sequential(nn.Linear(3 * (32 + 3), 128),
                                     nn.GELU(), nn.Linear(128, 1))
        nn.init.normal_(self.compare[-1].weight, std=.001)
        nn.init.zeros_(self.compare[-1].bias)

    def load_base(self, checkpoint):
        state = checkpoint['encoder'] if 'encoder' in checkpoint else checkpoint
        result = self.encoder.load_state_dict(state, strict=True)
        self.encoder.requires_grad_(True)
        return result

    def train(self, mode=True):
        super().train(mode)
        # Understanding detector follows train/eval mode with the rest of the model.
        return self

    def forward(self, x, valid, predictor_grad_mask=None):
        if x.ndim != 3 or x.shape[1:] != (32, 512):
            raise ValueError('x must be [batch,32,512] and end at arrived target t')
        valid = torch.as_tensor(valid, device=x.device, dtype=torch.bool)
        if valid.shape != (len(x), 3):
            raise ValueError('valid must be [batch,3] in horizon order 1/3/5')
        result = self.encoder(x)
        history = torch.stack([x[:, -1 - h] for h in HORIZONS], 1)
        target = x[:, -1].detach()
        if self.mode == 'forecast':
            # mask[i,j]=True forbids attention from i to later position j.
            causal = torch.ones(32, 32, device=x.device, dtype=torch.bool).triu(1)
            z = self.predictor(self.input_norm(x) + self.position, mask=causal)
            prefix = torch.stack([z[:, -1 - h] for h in HORIZONS], 1)
            predicted = history + .1 * self.predict_delta(prefix + self.horizon)
        else:
            predicted = history
        # Apply the configured task-gradient policy only to evidence scoring;
        # the actual-observation prediction loss retains the original tensor.
        score_prediction = predicted
        if self.mode == 'forecast' and predictor_grad_mask is not None:
            gm = torch.as_tensor(predictor_grad_mask, device=x.device, dtype=torch.bool).reshape(-1, 1, 1)
            score_prediction = torch.where(gm, predicted, predicted.detach())
        target_unit = F.normalize(target, dim=-1)[:, None, :]
        predicted_unit = F.normalize(score_prediction, dim=-1)
        diff = target_unit - predicted_unit
        cos_error = 1. - (target_unit * predicted_unit).sum(-1)
        distance = torch.log1p((target[:, None, :] - score_prediction).norm(dim=-1))
        magnitude = torch.log1p(target.norm(dim=-1))[:, None] - torch.log1p(score_prediction.norm(dim=-1))
        dense = self.diff_project(diff)
        features = torch.cat([dense, cos_error[..., None], distance[..., None], magnitude[..., None]], dim=-1)
        features = features * valid[..., None]
        comparison = features.reshape(len(x), -1)
        gate = 2. * torch.sigmoid(self.context_gate(result['features']))
        comparison = comparison * gate
        raw_correction = self.compare(comparison).squeeze(-1)
        correction = 2. * torch.tanh(raw_correction / 2.)
        correction = correction * valid.any(dim=1)
        if self.mode == 'current':
            correction = correction * 0.
        return dict(logits=result['logits'] + correction, base_logits=result['logits'], auxiliary_logits=correction,
                    correction=correction, predicted=predicted, history=history,
                    target=target, valid=valid)


def prediction_loss(out):
    """Actual arrived targets only; mask unavailable horizons and short videos.

    Relative feature regression is normalized by the real target motion, to make
    near-static scene identity less dominant. This is a self-supervised temporal
    objective, not a claim that prediction error labels anomalies.
    """
    valid = out['valid'].bool()
    pred, history = out['predicted'], out['history']
    if not valid.any():
        return pred.sum() * 0.
    target = out['target'][:, None, :].expand_as(pred)
    p, h, y = pred[valid].float(), history[valid].float(), target[valid].float()
    cosine = (1. - F.cosine_similarity(p, y, dim=-1)).mean()
    squared_error = (p - y).square().mean(-1)
    motion_scale = (y - h).square().mean(-1).detach().clamp_min(1e-3)
    relative = (squared_error / motion_scale).clamp_max(20.).mean()
    return cosine + .05 * relative


def base_objective(out, labels, count):
    """Weak-video MIL, applied to the final inference logits."""
    x = out['logits'].reshape(len(labels), count)
    labels = torch.as_tensor(labels, device=x.device)
    normal, positive = x[labels == 0], x[labels == 1]
    if len(normal) == 0 or len(positive) == 0:
        raise ValueError('MIL batches must contain normal and anomalous videos')
    k = min(4, count)
    top = positive.topk(k, dim=1).values
    return (F.softplus(normal).mean() + .5 * F.softplus(normal.topk(k, dim=1).values).mean()
            - (torch.logsumexp(F.logsigmoid(top), dim=1) - math.log(k)).mean())


def hard_normal_rank_loss(out,labels,count,margin):
    x=out['logits'].reshape(len(labels),count)
    labels=torch.as_tensor(labels,device=x.device)
    normal=x[labels==0];positive=x[labels==1]
    if not len(normal) or not len(positive):raise ValueError('normal and positive video bags required')
    hard=normal.topk(min(4,count),dim=1).values.mean(dim=1).max()
    top=positive.topk(min(4,count),dim=1).values.mean(dim=1)
    return F.softplus(margin+hard-top).mean()
