# -*- coding: utf-8 -*-
# spike_op_census.py, but exact sops on binary input that matches no spike train.
# other args pass through to the census; adds _runner (settings, sha256s) to --out
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import sys
import json
import hashlib
import argparse
import importlib.util
from pathlib import Path
from typing import List, Optional

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))


def _parse_list(spec: Optional[str], cast):
    if spec is None:
        return None
    if spec.strip().lower() == "none":
        return []
    return [cast(x) for x in spec.split(",") if x.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--tsub_values", default=None, help="T_sub values, comma separated")
    ap.add_argument("--tsub1_ratio_controls", default=None,
                    help="ratio controls at T_sub 1, comma separated, or 'none'")
    ap.add_argument("--exact_binary", default="on", choices=["on", "off"],
                    help="exact sops on binary input matched to no locus")
    ap.add_argument("--counter_file", default=None, help="counter module to load instead of the repo copy")
    ap.add_argument("--out", required=True)
    a, rest = ap.parse_known_args(argv)

    import mvbasnn.spiking_port  # noqa: F401  package first
    if a.counter_file is not None:
        cpath = Path(a.counter_file).resolve()
        spec = importlib.util.spec_from_file_location("mvbasnn.spiking_port.spike_op_counter", str(cpath))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["mvbasnn.spiking_port.spike_op_counter"] = mod
        spec.loader.exec_module(mod)
    else:
        cpath = _HERE.parent / "spiking_port" / "spike_op_counter.py"
    from mvbasnn.experiments import spike_op_census as census
    from mvbasnn.spiking_port.spike_op_counter import SpikeOpProbe

    tv = _parse_list(a.tsub_values, int)
    rc = _parse_list(a.tsub1_ratio_controls, float)
    if tv is not None:
        census.TSUB_VALUES = tv
    if rc is not None:
        census.TSUB1_RATIO_CONTROLS = rc
    if a.exact_binary == "on":
        class _ExactBinaryProbe(SpikeOpProbe):
            def __init__(self, net, enabled: bool = False):
                super().__init__(net, enabled=enabled, count_binary_unmatched=True)
        census.SpikeOpProbe = _ExactBinaryProbe

    rc_main = census.main(list(rest) + ["--out", a.out])
    if rc_main != 0:
        return rc_main
    out = Path(a.out)
    if not out.exists():
        print("no output written", flush=True)
        return 3
    doc = json.load(open(out))
    doc["_runner"] = {
        "script": "src/mvbasnn/experiments/" + Path(__file__).name,
        "tsub_values": list(census.TSUB_VALUES),
        "tsub1_ratio_controls": list(census.TSUB1_RATIO_CONTROLS),
        "count_binary_unmatched": bool(a.exact_binary == "on"),
        "counter_sha256": _sha256(cpath),
        "counter_from_repository": bool(a.counter_file is None),
        "census_sha256": _sha256(Path(census.__file__).resolve()),
    }
    json.dump(doc, open(out, "w"), indent=2)
    print("_runner added to %s" % out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
