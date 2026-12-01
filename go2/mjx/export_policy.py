import argparse
import os
import pickle
import re
import numpy as np
from go2.envs.brax_policy import BraxPolicy

ACTIVATION="silu"

def policy_from_params(params, action_size, meta=None):
    """Build a BraxPolicy from brax's (normalizer, policy, value) params tuple."""
    normalizer, policy = params[0], params[1]
    layers = policy["params"]

    def index(name):
        m = re.fullmatch(r"hidden_(\d+)", name)
        if m is None:
            raise ValueError("unexpected layer %r in policy params" % name)
        return int(m.group(1))

    names = sorted(layers, key=index)
    return BraxPolicy(
        obs_mean=np.asarray(normalizer.mean),
        obs_std=np.asarray(normalizer.std),
        weights=[np.asarray(layers[n]["kernel"]) for n in names],
        biases=[np.asarray(layers[n]["bias"]) for n in names],
        action_size=action_size,
        activation=ACTIVATION,
        meta=meta,
    )


def export(params, out_path, action_size, meta=None):
    policy = policy_from_params(params, action_size, meta)
    policy.save(out_path)
    return policy


def main():
    p = argparse.ArgumentParser(description="Exporting a Brax PPO policy")
    p.add_argument("checkpoint", help="brax params pickle from mjx/train_mjx.py")
    p.add_argument("--out", default=None, help="default: same name, .npz")
    p.add_argument("--action-size", type=int, default=12)
    args = p.parse_args()

    with open(args.checkpoint, "rb") as f:
        params = pickle.load(f)
    out = args.out or os.path.splitext(args.checkpoint)[0] + ".npz"
    policy = export(params, out, args.action_size,
                    meta={"source": os.path.basename(args.checkpoint)})
    print("exported %s -> %s  (%d -> %s -> %d, %s)" % (
        args.checkpoint, out, policy.obs_size,
        " -> ".join(str(w.shape[1]) for w in policy.weights[:-1]),
        policy.action_size, policy.activation))


if __name__ == "__main__":
    main()