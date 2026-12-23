"""
Post-training objectives, as plain functions on logits and log-probabilities.

Shapes: logits (batch, time, vocab), labels (batch, time) with -100 where a
position is not trained. Every function is tested offline in tests/test_align.py.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE = -100


def token_logprobs(logits: torch.Tensor, labels: torch.Tensor):
    """Log-probability of each label given the tokens before it, and its mask."""
    logits, targets = logits[:, :-1].float(), labels[:, 1:]
    mask = targets != IGNORE
    flat = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           targets.reshape(-1), ignore_index=IGNORE, reduction="none")
    return -flat.view(targets.shape), mask


def sft_loss(logits, labels) -> torch.Tensor:
    logp, mask = token_logprobs(logits, labels)
    return -(logp * mask).sum() / mask.sum().clamp(min=1)


def distill_loss(student_logits, teacher_logits, labels, beta: float = 0.5,
                 temperature: float = 1.0) -> torch.Tensor:
    """
    Generalised Jensen-Shannon divergence between teacher and student (GKD).

    beta=0 is the forward KL(teacher || student), which covers every mode of the
    teacher. beta=1 is the reverse KL(student || teacher), which avoids what the
    teacher would not say. Values between mix the two and stay bounded.
    """
    mask = labels[:, 1:] != IGNORE
    vocab = min(student_logits.size(-1), teacher_logits.size(-1))   # padding rows differ
    s = F.log_softmax(student_logits[:, :-1, :vocab][mask].float() / temperature, -1)
    t = F.log_softmax(teacher_logits[:, :-1, :vocab][mask].float() / temperature, -1)
    if beta == 0:
        divergence = (t.exp() * (t - s)).sum(-1)
    elif beta == 1:
        divergence = (s.exp() * (s - t)).sum(-1)
    else:
        mix = torch.log((beta * t.exp() + (1 - beta) * s.exp()).clamp_min(1e-12))
        divergence = (beta * (t.exp() * (t - mix)).sum(-1)
                      + (1 - beta) * (s.exp() * (s - mix)).sum(-1))
    return divergence.sum() / mask.sum().clamp(min=1) * temperature ** 2


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta: float = 0.1,
             label_smoothing: float = 0.0):
    """
    Direct preference optimisation on summed response log-probabilities.

    label_smoothing is the assumed share of wrong preference labels (cDPO). AI
    feedback is noisy, so it should not be zero there. Returns loss, accuracy.
    """
    margin = beta * ((chosen - ref_chosen) - (rejected - ref_rejected))
    loss = (-(1 - label_smoothing) * F.logsigmoid(margin)
            - label_smoothing * F.logsigmoid(-margin)).mean()
    return loss, (margin > 0).float().mean()


def reward_loss(chosen: torch.Tensor, rejected: torch.Tensor):
    """Bradley-Terry loss of a reward model. Returns loss, accuracy."""
    return -F.logsigmoid(chosen - rejected).mean(), (chosen > rejected).float().mean()


def group_advantages(rewards: torch.Tensor, group: int, eps: float = 1e-4) -> torch.Tensor:
    """Normalise rewards within the samples of each prompt. Equal rewards give zero."""
    table = rewards.view(-1, group)
    centred = table - table.mean(1, keepdim=True)
    return (centred / (table.std(1, unbiased=False, keepdim=True) + eps)).view(-1)


def grpo_loss(logp, old_logp, ref_logp, mask, advantages, clip: float = 0.2,
              kl_weight: float = 0.05):
    """
    Clipped policy gradient with group-relative advantages (GRPO).

    The KL term is the low-variance estimator exp(d) - d - 1 with d = ref - new.
    It is never negative and holds the policy near the reference, which limits
    how far it can exploit flaws of the reward. Returns loss, mean KL.
    """
    ratio = torch.exp(logp - old_logp)
    advantage = advantages[:, None]
    gain = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    delta = ref_logp - logp
    kl = torch.exp(delta) - delta - 1
    lengths = mask.sum(1).clamp(min=1)
    per_sequence = ((-gain + kl_weight * kl) * mask).sum(1) / lengths
    return per_sequence.mean(), ((kl * mask).sum(1) / lengths).mean().detach()
