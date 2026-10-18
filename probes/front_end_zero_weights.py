"""zero weights in the eight substrate convolutions of the five front ends; loop kernels for contrast."""
# exact count == all-ones count iff no weight is zero
import json, os
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
CKPT = os.path.join(REPO, "results")
OUT = os.path.join(HERE, "front_end_zero_weights.json")
EIGHT = ["substrate.conv_in", "substrate.blocks.0.conv1", "substrate.blocks.0.conv2", "substrate.blocks.1.conv1",
         "substrate.blocks.1.conv2", "substrate.blocks.2.conv1", "substrate.blocks.2.conv2", "substrate.conv_out"]
SPIKE_FED = ["substrate.conv_in", "substrate.blocks.0.conv1", "substrate.blocks.1.conv1", "substrate.blocks.2.conv1"]


def main():
    out = {"networks": {}}
    for s in range(5):
        name = "checkpoints/front_end_seed%d.pt" % s
        sd = torch.load(os.path.join(CKPT, name), map_location="cpu", weights_only=True)
        convs = {}
        for k in EIGHT:
            w = sd[k + ".weight"]
            convs[k] = {"shape": list(w.shape), "numel": int(w.numel()), "zeros": int((w == 0).sum())}
        loop = {}
        for k, w in sd.items():
            if k.startswith("sidecar.") and k.endswith(".weight"):
                loop[k[:-len(".weight")]] = {"shape": list(w.shape), "numel": int(w.numel()), "zeros": int((w == 0).sum())}
        out["networks"][str(s)] = {
            "file": "results/" + name,
            "front_end_convolutions": convs,
            "zeros_eight": sum(c["zeros"] for c in convs.values()), "numel_eight": sum(c["numel"] for c in convs.values()),
            "zeros_spike_fed": sum(convs[k]["zeros"] for k in SPIKE_FED), "numel_spike_fed": sum(convs[k]["numel"] for k in SPIKE_FED),
            "loop_kernels_for_contrast": loop,
            "loop_zeros": sum(c["zeros"] for c in loop.values()), "loop_numel": sum(c["numel"] for c in loop.values()),
        }
    nets = out["networks"].values()
    out["front_end_zeros_total"] = sum(n["zeros_eight"] for n in nets)
    out["front_end_numel_total"] = sum(n["numel_eight"] for n in nets)
    out["spike_fed_zeros_total"] = sum(n["zeros_spike_fed"] for n in nets)
    out["spike_fed_numel_total"] = sum(n["numel_spike_fed"] for n in nets)
    out["loop_zeros_total"] = sum(n["loop_zeros"] for n in nets)
    out["loop_numel_total"] = sum(n["loop_numel"] for n in nets)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("front end %d/%d zero, spike-fed %d/%d, loop %d/%d" % (
        out["front_end_zeros_total"], out["front_end_numel_total"], out["spike_fed_zeros_total"], out["spike_fed_numel_total"],
        out["loop_zeros_total"], out["loop_numel_total"]))
    print("wrote", os.path.relpath(OUT, REPO))


if __name__ == "__main__":
    main()
