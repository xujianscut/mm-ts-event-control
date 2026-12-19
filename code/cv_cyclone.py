"""气旋任务按风暴分组 5 折 CV(rebuttal P1):
  (1) 跨模态集成 vs 同模态集成(净增益),全部风暴都进测试集以提高功效;
  (2) 预训练初始化+辅助损失的联合微调:跨模态(time+image) vs 同模态(best+best)。
协议同 cv_me.py:test=fold_f, val=fold_{f+1}, train=其余三折;最强模态在每个(fold,seed)内按 val 选。
每个 fold 一个作业,输出 ~/cvcyc/<ds>_f<fold>.npz(折外概率),由 cv_cyclone_agg.py 汇总。"""
import os, argparse, copy, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import f1_score
from train_v2_raiden import prepare, TimeEnc, ImgEnc, DEV
def macro(y, p): return f1_score(y, p, average="macro", zero_division=0)
NF = 5

def folds_of(gid):
    gs = np.array(sorted(set(gid))); rng = np.random.RandomState(0); rng.shuffle(gs)
    fold_of_g = {g: i % NF for i, g in enumerate(gs)}
    return np.array([fold_of_g[g] for g in gid])

def head(d, nC): return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, nC))

class Single(nn.Module):
    def __init__(s, m, C, nC):
        super().__init__(); s.m = m; s.e = TimeEnc(C) if m == "time" else ImgEnc(); s.h = head(s.e.out, nC)
    def forward(s, b): return s.h(s.e(b[s.m])), []

class Joint(nn.Module):
    """两个专家的编码器+各自的头(作辅助头)初始化,融合头随机初始化。"""
    def __init__(s, x1, x2, nC):
        super().__init__(); s.m1, s.m2 = x1.m, x2.m
        s.e1, s.e2 = copy.deepcopy(x1.e), copy.deepcopy(x2.e); s.a1, s.a2 = copy.deepcopy(x1.h), copy.deepcopy(x2.h)
        s.f = head(s.e1.out + s.e2.out, nC)
    def forward(s, b):
        z1, z2 = s.e1(b[s.m1]), s.e2(b[s.m2]); return s.f(torch.cat([z1, z2], -1)), [s.a1(z1), s.a2(z2)]

def fit(net, D, T, tr, va, te, seed, groups, epochs, patience, bs=128):
    torch.manual_seed(seed); np.random.seed(seed); nC = int(D["nC"]); y = T["y"]
    cw = np.bincount(D["y"][tr], minlength=nC).astype(np.float32); cw = cw.sum() / (cw + 1e-6); cw /= cw.mean()
    lf = nn.CrossEntropyLoss(weight=torch.tensor(cw).to(DEV))
    opt = torch.optim.Adam(groups, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    def bat(ix): return {"time": T["ti"][ix].to(DEV), "image": T["im"][ix].to(DEV)}, y[ix].to(DEV)
    def prob(ix):
        net.eval(); P = []
        with torch.no_grad():
            for k in range(0, len(ix), 256): b, _ = bat(ix[k:k+256]); P.append(torch.softmax(net(b)[0], -1).cpu().numpy())
        return np.concatenate(P)
    best, stt, bad = -1, None, 0
    for e in range(epochs):
        net.train(); rr = np.random.RandomState(seed * 100 + e); o = tr.copy(); rr.shuffle(o)
        for k in range(0, len(o), bs):
            b, yb = bat(o[k:k+bs]); opt.zero_grad(); out, aux = net(b)
            loss = lf(out, yb) + (sum(lf(a, yb) for a in aux) / len(aux) if aux else 0.0)
            loss.backward(); opt.step()
        sch.step(); vf = macro(D["y"][va], prob(va).argmax(1))
        if vf > best: best, stt, bad = vf, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(stt); return best, prob(te).astype(np.float16)

def train_single(D, T, m, tr, va, te, seed):
    net = Single(m, D["times"].shape[-1], int(D["nC"])).to(DEV)
    v, p = fit(net, D, T, tr, va, te, seed, [{"params": net.parameters(), "lr": 1e-3}], 60, 12); return net, v, p

def train_joint(D, T, x1, x2, tr, va, te, seed):
    net = Joint(x1, x2, int(D["nC"])).to(DEV)
    enc = list(net.e1.parameters()) + list(net.e2.parameters()) + list(net.a1.parameters()) + list(net.a2.parameters())
    return fit(net, D, T, tr, va, te, seed, [{"params": enc, "lr": 1e-4}, {"params": net.f.parameters(), "lr": 1e-3}], 30, 8)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(2026, 2036))); a = ap.parse_args()
    D = prepare(a.dataset); gid = np.load(f"/home/jianxu/gid_{a.dataset}.npy", allow_pickle=True).astype(str)
    assert len(gid) == len(D["y"]), (len(gid), len(D["y"]))
    fo = folds_of(gid); te = np.where(fo == a.fold)[0]; va = np.where(fo == (a.fold + 1) % NF)[0]
    tr = np.where((fo != a.fold) & (fo != (a.fold + 1) % NF))[0]
    T = {"y": torch.tensor(D["y"]), "ti": torch.tensor(D["times"]), "im": torch.tensor(D["imgs"]).float() / 255.}
    print(f"[cvcyc {a.dataset} fold{a.fold}] N={len(fo)} tr/va/te={len(tr)}/{len(va)}/{len(te)} "
          f"storms te={len(set(gid[te]))} pos te={D['y'][te].mean():.3f} dev={DEV}", flush=True)
    keys = ["time", "image", "best2", "jx", "js"]; P = {k: [] for k in keys}; V = {k: [] for k in keys}; best_m = []
    for sd in a.seeds:
        t0 = time.time(); X = {}
        for m in ["time", "image"]:
            X[m], v, p = train_single(D, T, m, tr, va, te, sd); P[m].append(p); V[m].append(v)
        bm = max(["time", "image"], key=lambda m: V[m][-1]); best_m.append(bm)
        x2, v, p = train_single(D, T, bm, tr, va, te, sd + 1000); P["best2"].append(p); V["best2"].append(v)
        v, p = train_joint(D, T, X["time"], X["image"], tr, va, te, sd); P["jx"].append(p); V["jx"].append(v)
        v, p = train_joint(D, T, X[bm], x2, tr, va, te, sd); P["js"].append(p); V["js"].append(v)
        yt = D["y"][te]; f = {k: round(macro(yt, P[k][-1].argmax(1)), 4) for k in keys}
        print(f"  seed{sd} best={bm} {f} ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(os.path.expanduser("~/cvcyc"), exist_ok=True)
    np.savez_compressed(os.path.expanduser(f"~/cvcyc/{a.dataset}_f{a.fold}_s{a.seeds[0]}.npz"), te=te, y=D["y"][te], gid=gid[te],
                        seeds=np.array(a.seeds), best=np.array(best_m), **{f"p_{k}": np.stack(P[k]) for k in keys},
                        **{f"v_{k}": np.array(V[k]) for k in keys})
    print(f"CVCYC_DONE_{a.dataset}_f{a.fold}_s{a.seeds[0]}", flush=True)
