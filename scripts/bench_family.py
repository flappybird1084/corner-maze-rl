"""Benchmark 10c6 vs the 10c-family variants — all trained from 10c6's OWN toggles (same code, only
flags differ), so the comparison is confound-free. Metrics: acquisition fidelity (D / completion / idle),
reversal first-goal-correct, novel-route first-goal-correct. Memory-gentle: sequential presets + seeds.

Run:  python scripts/bench_family.py [train|score|all]
"""
from __future__ import annotations
import sys, io, os, glob, json, contextlib, gc
from pathlib import Path
import numpy as np
import torch

PROJ = Path(__file__).resolve().parent.parent
NB = "notebooks/10c6_chronological.ipynb"
SUBJECT, UNIT = "CM030", "pi_subject_CM030"
SEEDS = [0, 1, 2, 3, 4]
ACQ_TRIALS = 32
K_ENV = 6                      # env seeds per model seed for probes
GIDX = {0: (11, 1), 1: (11, 11), 2: (1, 11), 3: (1, 1)}

# Each variant = a toggle config of 10c6 (from its FAMILY_PRESETS). 'extra' overrides applied in setup().
PRESETS = {
    "10c2_bare":    dict(USE_NEIGHBOR_OCC=False, USE_GOAL_VECTOR=False, DISABLE_EARLY_STOP=False, SNAPSHOT_EVERY=0,  PRETRAIN_EPOCHS=0,  LAMBDA_STATE=0.0, LAMBDA_RETURN=0.0),
    "10c3_occ":     dict(USE_NEIGHBOR_OCC=True,  USE_GOAL_VECTOR=False, DISABLE_EARLY_STOP=False, SNAPSHOT_EVERY=0,  PRETRAIN_EPOCHS=0,  LAMBDA_STATE=0.0, LAMBDA_RETURN=0.0),
    "10c4_routine": dict(USE_NEIGHBOR_OCC=True,  USE_GOAL_VECTOR=False, DISABLE_EARLY_STOP=True,  SNAPSHOT_EVERY=5,  PRETRAIN_EPOCHS=0,  LAMBDA_STATE=0.0, LAMBDA_RETURN=0.0),
    "10c5_goal":    dict(USE_NEIGHBOR_OCC=True,  USE_GOAL_VECTOR=True,  DISABLE_EARLY_STOP=True,  SNAPSHOT_EVERY=5,  PRETRAIN_EPOCHS=0,  LAMBDA_STATE=0.0, LAMBDA_RETURN=0.0),
    "10c6_tt":      dict(USE_NEIGHBOR_OCC=True,  USE_GOAL_VECTOR=True,  DISABLE_EARLY_STOP=True,  SNAPSHOT_EVERY=5,  PRETRAIN_EPOCHS=20, LAMBDA_STATE=1.0, LAMBDA_RETURN=0.1),
}


def _cells(nb):
    return ["".join(c.get("source", [])) for c in json.load(open(nb))["cells"]]


def _trunc(src):
    i = src.find("# ── Smoke"); return src[:i] if i != -1 else src


def setup(mode, existing_run=None, train=False, suffix=None, extra=None):
    cells = _cells(PROJ / NB)
    ns = {"__name__": "__main__"}
    old = os.getcwd(); os.chdir(PROJ / "notebooks")
    for p in (PROJ / "scripts", PROJ / "src"):
        if str(p) not in sys.path: sys.path.insert(0, str(p))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(cells[5], ns)
            ns.update(MODE=mode, EXISTING_RUN=(str(existing_run) if existing_run else None),
                      SHOW_TQDM=False, USE_TORCH_COMPILE=False, EFFECTIVE_COMPILE=False,
                      SAVE_ATTENTION_PER_EPOCH=False, SAVE_PER_BATCH_LOSS=False,
                      SAVE_PROBE_ATTENTION=False, N_RUNS=len(SEEDS))
            if extra: ns.update(extra)
            if suffix: ns["RUN_NAME"] = ns["RUN_NAME"] + suffix
            exec(cells[7], ns); exec(cells[9], ns)
            if train: exec(_trunc(cells[11]), ns)
            exec(_trunc(cells[13]), ns)
            if train: exec(cells[15], ns)
            exec(cells[17], ns)
    finally:
        os.chdir(old)
    return ns


def load_ckpt(ns, path):
    sd = torch.load(path, map_location=ns["DEVICE"], weights_only=False)["state_dict"]
    m = ns["make_dt"](); m.load_state_dict(sd); m.eval(); return m


def run_acq(ns, model, rtg, seed):
    torch.manual_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        return ns["run_dt_episode"](model, session_type=ns["SESSION_TYPES"][0], subject=SUBJECT,
                                    target_rtg=rtg, max_steps=ACQ_TRIALS * 400, max_trials=ACQ_TRIALS,
                                    deterministic=True, seed=seed)


def acq_fidelity(ep, rat_lens):
    tids = ep["trial_ids"]; nc = int(ep["n_trials_completed"])
    lens = [sum(1 for t in tids if t == i) for i in range(nc)]
    rat_med = float(np.median(rat_lens))
    if lens:
        d = abs(np.median(lens) - rat_med) / rat_med \
            + 0.5 * abs(np.percentile(lens, 25) - np.percentile(rat_lens, 25)) / rat_med \
            + 0.5 * abs(np.percentile(lens, 75) - np.percentile(rat_lens, 75)) / rat_med
        ml = float(np.median(lens))
    else:
        d, ml = 5.0, None
    xy = [tuple(int(p) for p in l.split("_")[-3:][:2]) for l in ep["pose_labels"]]
    run = longest = 1
    for i in range(1, len(xy)):
        if tids[i] == tids[i - 1] and xy[i] == xy[i - 1]: run += 1; longest = max(longest, run)
        else: run = 1
    comp = nc / ACQ_TRIALS
    return {"D": float(d + max(0.0, (longest - 10) / 30.0) + 2.0 * (1 - comp)),
            "idle_max": int(longest), "completion": float(comp), "median_len": ml}


def probe_correct(ns, model, probe, seed, rtg):
    torch.manual_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        ep = ns["run_dt_episode"](model, session_type=probe, subject=SUBJECT, target_rtg=rtg,
                                  max_steps=4000, deterministic=True, seed=seed)
    tcs = ep["env_trial_configs"]; tids = ep["trial_ids"]; rew = ep["env_rewards"]
    ntr = (max(tids) + 1) if tids else 0
    pid = next((t for t in range(ntr) if t < len(tcs) and tcs[t][3] != "trained"), None)
    if pid is None: return None
    return 1.0 if sum(rew[i] for i in range(len(tids)) if tids[i] == pid) > 0.5 else 0.0


def train_preset(ns, name):
    """Train all seeds for one preset in its OWN namespace (encoder matches the checkpoint). Reuse if done."""
    existing = [d for d in sorted(glob.glob(str(PROJ / f"data/runs/*-fam-{name}_*")))
                if all((Path(d) / UNIT / f"seed_{s}/model_best.pt").is_file() for s in SEEDS)]
    if existing:
        print(f"  [{name}] reuse {Path(existing[0]).name}", flush=True); return Path(existing[0])
    unit = ns["TRAINING_UNITS"][0]; rr = Path(ns["RUN_ROOT"])
    import time
    for seed in SEEDS:
        sd = ns["seed_dir"](unit, seed)
        if (sd / "model_best.pt").is_file(): continue
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            tl, vl, full = ns["make_loaders"](unit, seed)
            ns["train_one_unit"](unit, seed, tl, vl, full, sd)
            del tl, vl, full
        torch.cuda.empty_cache(); gc.collect()
        print(f"  [{name}] seed {seed} trained {time.time()-t0:.0f}s", flush=True)
    return rr


def score_preset(ns, name, rr, anchor, rat_lens):
    import pandas as pd
    acc = {"D": [], "idle_max": [], "completion": [], "median_len": [], "rev": [], "nov": [], "wm": []}
    for seed in SEEDS:
        ck = Path(rr) / UNIT / f"seed_{seed}/model_best.pt"
        model = load_ckpt(ns, ck)
        f = acq_fidelity(run_acq(ns, model, anchor, seed), rat_lens)
        for k in ("D", "idle_max", "completion", "median_len"): acc[k].append(f[k])
        for es in range(K_ENV):
            r = probe_correct(ns, model, "PI reversal no cue", seed * 1000 + es, anchor)
            n = probe_correct(ns, model, "PI novel route no cue", seed * 1000 + es, anchor)
            if r is not None: acc["rev"].append(r)
            if n is not None: acc["nov"].append(n)
        cp = Path(rr) / UNIT / f"seed_{seed}/curves.parquet"
        if cp.is_file() and "state_acc" in pd.read_parquet(cp).columns:
            acc["wm"].append(pd.read_parquet(cp).state_acc.max())
        del model; torch.cuda.empty_cache(); gc.collect()
    ml = [x for x in acc["median_len"] if x is not None]
    return {"variant": name, "acqD_med": float(np.median(acc["D"])), "acqD_worst": float(np.max(acc["D"])),
            "idle_max": int(np.max(acc["idle_max"])), "completion": float(np.mean(acc["completion"])),
            "median_len": float(np.mean(ml)) if ml else float("nan"),
            "reversal_correct": float(np.mean(acc["rev"])) if acc["rev"] else float("nan"),
            "novel_correct": float(np.mean(acc["nov"])) if acc["nov"] else float("nan"),
            "wm_acc": float(np.mean(acc["wm"])) if acc["wm"] else float("nan")}


def main(stage="all"):
    import pandas as pd
    rows = []; rat_med = None
    for name in PRESETS:
        print(f"=== {name} ===", flush=True)
        # per-preset namespace so make_dt's encoder matches this variant's checkpoint; only one alive at a time.
        ns = setup("train", train=True, suffix=f"-fam-{name}", extra=PRESETS[name])
        anchor = float(ns["SUBJECT_RTG"][SUBJECT]); rat_lens = np.asarray(ns["SUBJECT_LATE_ACQ_STARTS"][SUBJECT], float)
        rat_med = float(np.median(rat_lens))
        rr = train_preset(ns, name)
        if stage != "train":
            rows.append(score_preset(ns, name, rr, anchor, rat_lens))
            print(f"  scored: {rows[-1]}", flush=True)
        del ns; torch.cuda.empty_cache(); gc.collect()
    if rows:
        df = pd.DataFrame(rows); df.to_parquet(PROJ / "data/runs/_family_bench.parquet", index=False)
        present(df, rat_med)


def present(df, rat_med):
    print("\n" + "=" * 110)
    print(f"10c6 vs 10c-FAMILY — argmax acq @ anchor; rat med len {rat_med:.0f}; rat novel~0.61, reversal~0.40")
    print("=" * 110)
    h = (f"{'variant':>13} | {'acqD med/worst':>15} | {'completion':>10} | {'idle_max':>8} | "
         f"{'reversal✓':>9} | {'novel✓':>7} | {'WM acc':>7}")
    print(h); print("-" * len(h))
    for _, r in df.iterrows():
        print(f"{r.variant:>13} | {r.acqD_med:>6.2f}/{r.acqD_worst:<7.1f} | {100*r.completion:>9.0f}% | "
              f"{r.idle_max:>8} | {100*r.reversal_correct:>8.0f}% | {100*r.novel_correct:>6.0f}% | "
              f"{r.wm_acc:>7.3f}")
    print("\nlower acqD = more rat-like; completion/idle = anti-freeze; novel✓ = the hard transfer target.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
