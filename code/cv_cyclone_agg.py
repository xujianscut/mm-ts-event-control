"""汇总 cv_cyclone.py 的 5 折折外预测:每个 seed 在全部样本上算 macro-F1,对 seed 取平均;
按风暴整组配对 bootstrap(所有方法共用同一次重抽)。输出 CVAGG_JSON。"""
import sys, glob, json, os
import numpy as np

ds = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
# 每个 fold 可能分成多个 seed 段文件(<ds>_f<k>_s<seed0>.npz),按 seed 拼接
KEYS = ["time", "image", "best2", "jx", "js"]
Z = []
for k in range(5):
    fs = sorted(glob.glob(os.path.expanduser(f"~/cvcyc/{ds}_f{k}_s*.npz"))); assert fs, f"fold {k} 缺文件"
    zs = [dict(np.load(f, allow_pickle=True)) for f in fs]
    assert all((z["te"] == zs[0]["te"]).all() for z in zs)
    m = {"te": zs[0]["te"], "y": zs[0]["y"], "gid": zs[0]["gid"], "seeds": np.concatenate([z["seeds"] for z in zs]),
         "best": np.concatenate([z["best"] for z in zs]), **{f"p_{q}": np.concatenate([z[f"p_{q}"] for z in zs]) for q in KEYS}}
    o = np.argsort(m["seeds"]); m["seeds"] = m["seeds"][o]; m["best"] = m["best"][o]
    for q in KEYS: m[f"p_{q}"] = m[f"p_{q}"][o]
    Z.append(m)
print(f"[agg {ds}] seeds per fold:", [len(z["seeds"]) for z in Z])
te = np.concatenate([z["te"] for z in Z]); assert len(te) == len(set(te.tolist())), "test 重叠"
y = np.concatenate([z["y"] for z in Z]).astype(int); gid = np.concatenate([z["gid"] for z in Z]).astype(str)
seeds = Z[0]["seeds"]; assert all((z["seeds"] == seeds).all() for z in Z)
def cat(k): return np.concatenate([z[f"p_{k}"].astype(np.float32)[..., 1] for z in Z], axis=1)   # [S, N] 正类概率
pt, pi, pb2, pjx, pjs = cat("time"), cat("image"), cat("best2"), cat("jx"), cat("js")
best = np.concatenate([np.repeat(z["best"][:, None], len(z["te"]), 1) for z in Z], axis=1)       # [S, N]
pbest = np.where(best == "time", pt, pi)
M = {"time": pt, "image": pi, "best": pbest, "ens": (pt + pi) / 2, "ctrl": (pbest + pb2) / 2, "jx": pjx, "js": pjs}
names = list(M); pred = np.stack([(M[k] >= 0.5).astype(int) for k in names], 2)                  # [S, N, K] (argmax 二分类)
S, N, K = pred.shape

# 每组每 seed 每方法的 tp/fp/fn/tn
gs, ginv = np.unique(gid, return_inverse=True); G = len(gs)
yy = y[None, :, None]
parts = [(pred == 1) & (yy == 1), (pred == 1) & (yy == 0), (pred == 0) & (yy == 1), (pred == 0) & (yy == 0)]
cnt = np.zeros((G, S, K, 4))
for c, m in enumerate(parts):
    for s in range(S):
        for k in range(K): cnt[:, s, k, c] = np.bincount(ginv, weights=m[s, :, k], minlength=G)

def mf1(tot):   # tot [..., 4] -> 二分类 macro-F1
    tp, fp, fn, tn = (tot[..., i] for i in range(4))
    f1p = np.where(2*tp+fp+fn > 0, 2*tp / np.maximum(2*tp+fp+fn, 1e-9), 0)
    f1n = np.where(2*tn+fn+fp > 0, 2*tn / np.maximum(2*tn+fn+fp, 1e-9), 0)
    return (f1p + f1n) / 2

point = mf1(cnt.sum(0))                     # [S, K]
mean = point.mean(0); sd = point.std(0, ddof=1)
rng = np.random.RandomState(1); flat = cnt.reshape(G, -1); boots = np.empty((B, K))
for b0 in range(0, B, 500):
    nb = min(500, B - b0); W = rng.multinomial(G, np.ones(G) / G, size=nb).astype(float)
    boots[b0:b0+nb] = mf1((W @ flat).reshape(nb, S, K, 4)).mean(1)
ix = {k: i for i, k in enumerate(names)}
CONTRASTS = [("ens", "ctrl"), ("jx", "js"), ("ens", "best"), ("jx", "best"), ("jx", "ens"), ("js", "ctrl")]
res = {"ds": ds, "N": int(N), "storms": int(G), "pos": round(float(y.mean()), 4), "seeds": int(S),
       "best_counts": {m: int((best[:, 0] == m).sum()) for m in ["time", "image"]},
       "f1": {k: [round(float(mean[ix[k]]), 4), round(float(sd[ix[k]]), 4)] for k in names}, "contrasts": {}}
for a, b in CONTRASTS:
    d = boots[:, ix[a]] - boots[:, ix[b]]; pt_ = float(mean[ix[a]] - mean[ix[b]])
    ps = point[:, ix[a]] - point[:, ix[b]]
    res["contrasts"][f"{a}-{b}"] = {"diff": round(pt_, 4), "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                                    "p2": round(float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 4),
                                    "seeds_pos": f"{int((ps > 0).sum())}/{S}"}
# 误差多样性:集成成员之间
def div(a, b):
    pa, pb = (a >= .5), (b >= .5); return float((pa != pb).mean()), float(((pa != y) & (pb != y)).mean())
dx = np.array([div(pt[s], pi[s]) for s in range(S)]).mean(0); dc = np.array([div(pbest[s], pb2[s]) for s in range(S)]).mean(0)
res["diversity"] = {"cross_disagree": round(dx[0], 4), "cross_doublefault": round(dx[1], 4),
                    "ctrl_disagree": round(dc[0], 4), "ctrl_doublefault": round(dc[1], 4)}
# 条件置换(score-stratified):在(fold, best 分数十分位)层内打乱另一成员的概率,看集成 F1 掉多少。
# 跨模态集成打乱 aux 模态;同模态 control 打乱 best2 作参照。
from sklearn.metrics import f1_score
fold = np.concatenate([np.full(len(z["te"]), i) for i, z in enumerate(Z)])
paux = np.where(best == "time", pi, pt); R = 100; prng = np.random.RandomState(7); cp = {"cross": [], "ctrl": []}
for s in range(S):
    q = np.zeros(N, int)
    for f in range(5):
        m = fold == f; q[m] = np.minimum((np.argsort(np.argsort(pbest[s, m])) * 10) // m.sum(), 9)
    strata = [np.where((fold == f) & (q == d))[0] for f in range(5) for d in range(10)]
    for name, other in [("cross", paux[s]), ("ctrl", pb2[s])]:
        f0 = f1_score(y, ((pbest[s] + other) / 2 >= .5).astype(int), average="macro")
        fp = []
        for _ in range(R):
            o = other.copy()
            for st in strata: o[st] = o[prng.permutation(st)]
            fp.append(f1_score(y, ((pbest[s] + o) / 2 >= .5).astype(int), average="macro"))
        cp[name].append((f0 - np.mean(fp), np.mean(np.array(fp) >= f0)))
res["cond_perm"] = {k: {"drop": round(float(np.mean([v[0] for v in cp[k]])), 4),
                        "drop_sd": round(float(np.std([v[0] for v in cp[k]], ddof=1)), 4),
                        "perm_p_max": round(float(np.max([v[1] for v in cp[k]])), 4)} for k in cp}
print(json.dumps(res, indent=1)); print("CVAGG_JSON " + json.dumps(res))
