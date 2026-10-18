# which ckpt tensors are identical across seeds 0-4 (sha1 of the bytes), and the loop's share of elements
import torch, hashlib, collections
base="results/checkpoints/front_end_seed%d.pt"
sds=[0,1,2,3,4]
sd0=torch.load(base%0, map_location="cpu", weights_only=True)
print("n keys:", len(sd0))
print("top-level groups:", dict(collections.Counter(k.split('.')[0] for k in sd0)))
print()
hashes={}
for s in sds:
    d=torch.load(base%s, map_location="cpu", weights_only=True)
    hashes[s]={k: hashlib.sha1(v.detach().cpu().numpy().tobytes()).hexdigest()[:10] for k,v in d.items()}
keys=list(sd0.keys())
diff=[k for k in keys if len({hashes[s][k] for s in sds})>1]
same=[k for k in keys if len({hashes[s][k] for s in sds})==1]
print("identical across seeds: %d / %d" % (len(same), len(keys)))
print("differing: %d / %d" % (len(diff), len(keys)))
print()
print("differing:")
for k in diff: print("   ", k, tuple(sd0[k].shape))
print()
print("identical:")
for k in same: print("   ", k, tuple(sd0[k].shape))

# loop share of the elements; the loop is the sidecar group
n_all = sum(int(v.numel()) for v in sd0.values())
n_loop = sum(int(v.numel()) for k, v in sd0.items() if k.split('.')[0] == "sidecar")
print()
print("elements: %d in all, %d in the loop (%.4f)" % (n_all, n_loop, n_loop / n_all))

import sys, json
if "--out" in sys.argv:
    out = sys.argv[sys.argv.index("--out") + 1]
    doc = {"checkpoints": [base % s for s in sds], "n_tensors": len(keys),
           "identical_across_seeds": same, "differing_across_seeds": diff,
           "groups": dict(collections.Counter(k.split('.')[0] for k in sd0)),
           "identical_by_group": dict(collections.Counter(k.split('.')[0] for k in same)),
           "elements_all": n_all, "elements_loop": n_loop, "loop_share": n_loop / n_all}
    with open(out, "w", newline="\n") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print("wrote %s" % out)
