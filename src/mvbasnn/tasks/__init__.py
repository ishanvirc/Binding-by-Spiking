# stimulus generators
from __future__ import annotations

from .curve_tracing import (
    Stimulus,
    make_30px_set,
    make_accuracy_set,
    make_bottleneck_set,
    make_train_curriculum,
    render_rgb,
)

__all__ = ["Stimulus", "make_30px_set", "make_accuracy_set", "make_bottleneck_set", "make_train_curriculum", "render_rgb"]
