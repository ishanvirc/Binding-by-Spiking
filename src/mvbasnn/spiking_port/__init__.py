"""stage 2: the rate loop as a side-car on the spiking MS-ResNet substrate (snnTorch; inner clock T_sub, outer T_loop)."""
from __future__ import annotations

from .spike_rate_bridge import SpikeRateBridge, to_rate, to_spike
from .ms_resnet import MembraneShortcutBlock, MSResNetFrontEnd
from .recurrent_loop import SideCarLoop
from .network import Stage2ANet

__all__ = ["SpikeRateBridge", "to_rate", "to_spike", "MembraneShortcutBlock",
           "MSResNetFrontEnd", "SideCarLoop", "Stage2ANet"]
