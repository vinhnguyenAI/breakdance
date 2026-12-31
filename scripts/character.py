"""Build the b-boy: morph the MakeHuman base mesh into an athletic young man,
fit clothes / hair / eyes to it, extract joint positions and skin weights.

Output: build/char.npz  (metres, Z up, character faces -Y, left = +X)
"""
import gzip, json, os, re, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build")
MP, MH = f"{ROOT}/mpfb_data", f"{ROOT}/mh_data"


def load_obj(path):
    v, vt, faces, fuv, groups, g = [], [], [], [], [], ""
    for l in open(path):
        p = l.split()
        if not p: continue
        if p[0] == "v": v.append([float(x) for x in p[1:4]])
        elif p[0] == "vt": vt.append([float(x) for x in p[1:3]])
        elif p[0] == "g": g = p[1]
        elif p[0] == "f":
            idx = [q.split("/") for q in p[1:]]
            faces.append([int(q[0]) - 1 for q in idx])
            fuv.append([int(q[1]) - 1 if len(q) > 1 and q[1] else 0 for q in idx])
            groups.append(g)
    return np.array(v), np.array(vt), faces, fuv, groups


def target(name, n):
    d = np.zeros((n, 3))
    with gzip.open(f"{MP}/targets/{name}.target.gz", "rt") as f:
        for l in f:
            p = l.split()
            if len(p) == 4 and p[0].isdigit(): d[int(p[0])] = [float(x) for x in p[1:]]
    return d


def fit_proxy(folder, name, V, scale_ref=None):
    """Fit an .mhclo proxy onto the morphed base mesh V (MakeHuman axes, dm)."""
    base = f"{MH}/{folder}/{name}"
    scale, refs, reading, delete, mode = {}, [], False, [], None
    for l in open(f"{base}.mhclo"):
        p = l.split()
        if not p or p[0].startswith("#"): continue
        if p[0] in ("x_scale", "y_scale", "z_scale"):
            scale["xyz".index(p[0][0])] = (int(p[1]), int(p[2]), float(p[3])); continue
        if p[0] == "verts": mode = "v"; continue
        if p[0] == "delete_verts": mode = "d"; continue
        if p[0][0].isalpha(): continue
        if mode == "v":
            if len(p) == 1: refs.append(([int(p[0])] * 3, [1, 0, 0], [0, 0, 0]))
            else: refs.append(([int(x) for x in p[:3]], [float(x) for x in p[3:6]], [float(x) for x in p[6:9]]))
        elif mode == "d":
            for a, b in re.findall(r"(\d+)(?:\s*-\s*(\d+))?", l):
                delete += range(int(a), int(b or a) + 1)
    idx = np.array([r[0] for r in refs]); w = np.array([r[1] for r in refs]); off = np.array([r[2] for r in refs])
    s = np.ones(3)
    for ax, (a, b, d) in scale.items(): s[ax] = abs(V[a, ax] - V[b, ax]) / d
    verts = (V[idx] * w[..., None]).sum(1) + off * s
    z = np.load(f"{base}.npz")
    return dict(v=verts, f=z["fvert"].astype(int), uv=z["texco"].astype(float), fuv=z["fuvs"].astype(int),
                idx=idx, w=w, delete=np.array(delete, int))


def to_blender(v): return np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1) * 0.1


def main():
    V, UV, F, FUV, G = load_obj(f"{MP}/3dobjs/base.obj")
    n = len(V)
    T = lambda s, w: target(s, n) * w
    muscle, weight, height, ideal = 0.82, 0.42, 0.56, 0.75     # 0..1 MakeHuman macro sliders
    race = {"caucasian": 0.45, "asian": 0.35, "african": 0.20}
    D = sum(T(f"macrodetails/{r}-male-young", w) for r, w in race.items())
    mus = {"averagemuscle": 2 * (1 - muscle), "maxmuscle": 2 * muscle - 1}
    wei = {"minweight": 1 - 2 * weight, "averageweight": 2 * weight}
    for m, a in mus.items():
        for k, b in wei.items():
            D += T(f"macrodetails/universal-male-young-{m}-{k}", a * b)
            D += T(f"macrodetails/height/male-young-{m}-{k}-minheight", a * b * (1 - 2 * height))
            D += T(f"macrodetails/proportions/male-young-{m}-{k}-idealproportions", a * b * (2 * ideal - 1))
    # b-boy build: strong shoulders, arms and lats
    for t, w in {"arms/l-upperarm-shoulder-muscle-incr": .1, "arms/r-upperarm-shoulder-muscle-incr": .1,
                 "arms/l-upperarm-muscle-incr": .4, "arms/r-upperarm-muscle-incr": .4,
                 "arms/l-lowerarm-muscle-incr": .4, "arms/r-lowerarm-muscle-incr": .4,
                 "torso/torso-muscle-dorsi-incr": .15, "torso/measure-shoulder-dist-decr": .35}.items():
        D += T(t, w)
    V = V + D
    body = np.array([g == "body" for g in G])
    ground = V[np.unique(np.concatenate([F[i] for i in np.where(body)[0]])), 1].min()
    V[:, 1] -= ground

    vg = json.load(open(f"{MP}/mesh_metadata/basemesh_vertex_groups.json"))
    rig = json.load(open(f"{MP}/rigs/standard/rig.default.json"))
    bones = rig.get("bones", rig)
    names = list(bones)
    VB = to_blender(V)

    def group(k):
        out = []
        for r in vg[k]:
            out += range(r[0], r[1] + 1) if isinstance(r, list) else [r]
        return out

    def pos(e):
        s = e["strategy"]
        if s == "CUBE": p = VB[group(e["cube_name"])].mean(0)
        elif s == "VERTEX": p = VB[e["vertex_index"]]
        elif s == "MEAN": p = VB[e["vertex_indices"]].mean(0)
        else: raise ValueError(e)
        return p + np.array(e.get("offset", [0, 0, 0]) or [0, 0, 0])
    heads = np.array([pos(bones[b]["head"]) for b in names])
    tails = np.array([pos(bones[b]["tail"]) for b in names])
    parents = np.array([names.index(bones[b]["parent"]) if bones[b]["parent"] else -1 for b in names])

    W = np.zeros((n, len(names)), np.float32)
    for b, lst in json.load(open(f"{MP}/rigs/standard/weights.default.json"))["weights"].items():
        for i, w in lst: W[i, names.index(b)] = w
    # helper geometry (clothes helpers) carry weights too; fill holes from nearest body vertex
    miss = np.where(W.sum(1) < 1e-4)[0]
    if len(miss):
        from scipy.spatial import cKDTree
        ok = np.where(W.sum(1) > 1e-4)[0]
        W[miss] = W[ok[cKDTree(VB[ok]).query(VB[miss])[1]]]
    W /= W.sum(1, keepdims=True)

    out = dict(bone_names=np.array(names), heads=heads, tails=tails, parents=parents)
    bf = [i for i in np.where(body)[0]]
    f4 = np.array([F[i] if len(F[i]) == 4 else F[i] + [F[i][0]] for i in bf])
    fu = np.array([FUV[i] if len(FUV[i]) == 4 else FUV[i] + [FUV[i][0]] for i in bf])
    nb = f4.max() + 1
    out.update(body_v=VB[:nb], body_f=f4, body_uv=UV, body_fuv=fu, body_w=W[:nb])

    items = {"suit": ("clothes/male_casualsuit06", "male_casualsuit06"), "shoes": ("clothes/shoes06", "shoes06"),
             "hair": ("hair/short04", "short04"), "eyes": ("eyes/high-poly", "high-poly"),
             "brows": ("eyebrows/eyebrow001", "eyebrow001"), "lashes": ("eyelashes/eyelashes02", "eyelashes02"),
             "teeth": ("teeth/teeth_base", "teeth_base")}
    for k, (d, nme) in items.items():
        p = fit_proxy(d, nme, V)
        w = (W[p["idx"]] * p["w"][..., None]).sum(1).clip(0)
        w /= w.sum(1, keepdims=True)
        out.update({f"{k}_v": to_blender(p["v"]), f"{k}_f": p["f"], f"{k}_uv": p["uv"], f"{k}_fuv": p["fuv"],
                    f"{k}_w": w, f"{k}_del": p["delete"]})
        print(k, p["v"].shape, p["f"].shape)
    np.savez_compressed(f"{ROOT}/char.npz", **out)
    print("height %.3f m" % VB[:nb, 2].max())
    for b in ("root", "spine05", "spine03", "spine01", "neck01", "head", "clavicle.L", "shoulder01.L", "upperarm01.L", "lowerarm01.L",
              "wrist.L", "finger3-1.L", "finger3-3.L", "upperleg01.L", "lowerleg01.L", "foot.L", "toe1-1.L"):
        i = names.index(b); print("%-14s" % b, heads[i].round(3), tails[i].round(3))


main()
