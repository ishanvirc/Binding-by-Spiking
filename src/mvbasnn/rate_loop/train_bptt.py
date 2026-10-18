# bptt + adam arm (Mollard only uses relearnn). same task, loss, action selection as train_relearnn
# grad through the whole unroll (up to t_max), adam steps. adam only gets requires_grad params so frozen ff stays put
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

REPO_EXPLOIT_PROB = 0.95  # eps 0.05, same as the relearnn arm
DEFAULT_LR = 1e-3


class BPTTTrainer:

    def __init__(self, model, lr: float = DEFAULT_LR, exploit_prob: float = REPO_EXPLOIT_PROB):
        self.m = model
        self.exploit_prob = exploit_prob
        trainable = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(trainable, lr=lr)
        self.n_trainable = sum(p.numel() for p in trainable)

    def _select(self, flat: torch.Tensor, explore: bool) -> int:
        if explore and np.random.rand() >= self.exploit_prob:
            with torch.no_grad():
                p = torch.softmax(flat - flat.max(), dim=0)
                return int(torch.multinomial(p, 1).item())
        return int(torch.argmax(flat).item())

    def step(self, stimulus: torch.Tensor, reward_fn: Callable[[int], float],
             explore: bool = True):
        # reward_fn: flat pixel action -> reward (1.2 or 0). returns (loss, action, reward, q_a)
        q, info = self.m(stimulus)
        flat = q.reshape(-1)
        action = self._select(flat, explore)
        q_a = flat[action]
        reward = float(reward_fn(action))
        loss = 0.5 * (reward - q_a) ** 2
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return float(loss.item()), action, reward, float(q_a.detach().item())


def _smoke() -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from mvbasnn.rate_loop.model import FFScaleSelect, Stage1RateRNN, rgb_to_input
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render_rgb
    from mvbasnn.common.seeding import make_rng

    torch.manual_seed(0)
    ff = FFScaleSelect()
    ff.freeze()
    net = Stage1RateRNN(ff)
    trainer = BPTTTrainer(net)

    ff_w0 = ff.ff0.weight.detach().clone()
    skip0_w0 = net.output_layer.skip[0].weight.detach().clone()

    stim = rgb_to_input(render_rgb(make_curve_stimulus(make_rng(0), length=7)))
    target = 932  # arbitrary
    loss, action, reward, q_a = trainer.step(stim, lambda a: 1.2 if a == target else 0.0)

    ff_changed = float((ff.ff0.weight - ff_w0).abs().max().item())
    skip0_changed = float((net.output_layer.skip[0].weight - skip0_w0).abs().max().item())
    print("bptt step: loss %.6f action %d reward %s q_a %.6f" % (loss, action, reward, q_a))
    print("  trainable %d  ff change %g  skip0 change %g" % (trainer.n_trainable, ff_changed, skip0_changed))
    assert ff_changed == 0.0, "frozen ff moved"
    assert skip0_changed > 0.0, "loop did not move"
    print("ok")


if __name__ == "__main__":
    _smoke()
