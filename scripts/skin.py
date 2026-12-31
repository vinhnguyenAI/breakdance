"""Skin the character with the solved motion; writes PC2 point caches (60 Hz, first PRE samples blend from the rest pose)."""
import sys, os, struct, numpy as np, mujoco
import physmodel as P
from trajopt import expm, logm

C = P.C; names = list(C["bone_names"]); heads, tails, par = C["heads"], C["tails"], C["parents"]
m = P.load(); d = mujoco.MjData(m); bid = {m.body(i).name: i for i in range(m.nbody)}
PRE = 60
order = []
def visit(i):
    if i in order: return
    if par[i] >= 0: visit(par[i])
    order.append(i)
for i in range(len(names)): visit(i)
frac = lambda A, B, w: A @ expm(w * logm(A.T @ B))
unit = P.unit


def split_twist(Rrel, axis):
    """Rrel = swing * twist(axis)"""
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(Rrel).ravel())
    ang = 2 * np.arctan2(q[1:] @ axis, q[0]); ang = (ang + np.pi) % (2 * np.pi) - np.pi
    return Rrel @ expm(-axis * ang), ang


ax_arm = {s: unit(P.H(f"lowerarm01.{s}") - P.H(f"upperarm01.{s}")) for s in "LR"}
ax_leg = {s: unit(P.H(f"lowerleg01.{s}") - P.H(f"upperleg01.{s}")) for s in "LR"}
ax_fore = {s: unit(P.H(f"wrist.{s}") - P.H(f"lowerarm01.{s}")) for s in "LR"}

# finger targets: flat on the floor / relaxed
flat = {}
for s in "LR":
    n, fw = P.palm_n[s], P.palm_fwd[s]; side = unit(np.cross(n, fw))
    for k in range(1, 6):
        base = heads[names.index(f"finger{k}-1.{s}")]
        d0 = unit(tails[names.index(f"finger{k}-3.{s}")] - base); pl = unit(d0 - n * (d0 @ n))
        if k > 1: pl = unit(fw + side * (pl @ side) * 1.5)      # splayed
        for j in range(1, 4):
            i = names.index(f"finger{k}-{j}.{s}"); a = unit(tails[i] - heads[i])
            t = unit(pl + n * ([.10, .02, -.02][j - 1] if k > 1 else [.05, .06, .0][j - 1]))
            c = np.cross(a, t); sn = np.linalg.norm(c); flat[i] = c / max(sn, 1e-9) * np.arctan2(sn, a @ t)


def bone_transforms(qpos, plant):
    """plant: (L, R) 0..1 hand flatness.  returns R[b], t[b]:  x = R x0 + t"""
    d.qpos[:] = qpos; mujoco.mj_kinematics(m, d)
    X = {b: d.xmat[i].reshape(3, 3).copy() for b, i in bid.items()}; pos = {b: d.xpos[i].copy() for b, i in bid.items()}
    R = [None] * len(names); T = np.zeros((len(names), 3)); fix = {}
    pick = {"root": X["pelvis"], "spine05": frac(X["pelvis"], X["abdomen"], .5), "spine04": X["abdomen"], "spine03": frac(X["abdomen"], X["chest"], .35),
            "spine02": frac(X["abdomen"], X["chest"], .75), "spine01": X["chest"],
            "neck01": frac(X["chest"], X["head"], .3), "neck02": frac(X["chest"], X["head"], .55), "neck03": frac(X["chest"], X["head"], .8), "head": X["head"]}
    fix.update({"root": "pelvis", "spine04": "abdomen", "neck01": "head"})
    for s in "LR":
        rel = X["clav" + s].T @ X["uarm" + s]; sw, tw = split_twist(rel, ax_arm[s]); A = X["clav" + s]
        pick[f"clavicle.{s}"] = A
        pick[f"shoulder01.{s}"] = frac(A, A @ sw, .30)
        pick[f"upperarm01.{s}"] = A @ sw @ expm(ax_arm[s] * tw * .35); pick[f"upperarm02.{s}"] = A @ sw @ expm(ax_arm[s] * tw * .85)
        F = X["fore" + s]; _, pr = split_twist(F.T @ X["hand" + s], ax_fore[s])
        pick[f"lowerarm01.{s}"] = F @ expm(ax_fore[s] * pr * .25); pick[f"lowerarm02.{s}"] = F @ expm(ax_fore[s] * pr * .7)
        pick[f"wrist.{s}"] = X["hand" + s]
        rel = X["pelvis"].T @ X["thigh" + s]; sw, tw = split_twist(rel, ax_leg[s]); A = X["pelvis"]
        pick[f"pelvis.{s}"] = frac(A, A @ sw, .12)
        pick[f"upperleg01.{s}"] = A @ sw @ expm(ax_leg[s] * tw * .4); pick[f"upperleg02.{s}"] = A @ sw @ expm(ax_leg[s] * tw * .9)
        pick[f"lowerleg01.{s}"] = pick[f"lowerleg02.{s}"] = X["shank" + s]; pick[f"foot.{s}"] = X["foot" + s]
        fix.update({f"clavicle.{s}": "clav" + s, f"upperarm01.{s}": "uarm" + s, f"lowerarm01.{s}": "fore" + s, f"wrist.{s}": "hand" + s,
                    f"upperleg01.{s}": "thigh" + s, f"lowerleg01.{s}": "shank" + s, f"foot.{s}": "foot" + s})
    for i in order:
        n, p = names[i], par[i]
        if n in pick: R[i] = pick[n]
        elif i in flat:
            w = plant[0 if n.endswith("L") else 1]; root = R[names.index("wrist." + n[-1])]
            sd, k = (1 if n[-1] == "L" else -1), int(n[6]); curl = (0 if k == 1 else (.10 + .05 * (k - 2)) * int(n[8]))      # relaxed fingers curl, more towards the little finger
            ax = np.cross(P.palm_fwd[n[-1]], P.palm_n[n[-1]])
            R[i] = root @ expm(ax * curl * (1 - w)) @ expm(flat[i] * w)
        else: R[i] = R[p]
        if n in fix: h = pos[fix[n]]
        else: h = heads[i] if p < 0 else R[p] @ heads[i] + T[p]
        T[i] = h - R[i] @ heads[i]
    return np.array(R), T


def lbs(V, W, R, T):
    A = np.einsum("vb,bij->vij", W, R); return np.einsum("vij,vj->vi", A, V) + W @ T


def dqs(V, W, R, T):
    Q = np.zeros((len(R), 4))
    for b in range(len(R)): mujoco.mju_mat2Quat(Q[b], R[b].ravel())
    D = np.zeros_like(Q)                                      # dual part = .5 * (0,t) * q
    t = T; w, x, y, z = Q.T
    D[:, 0] = -.5 * (t[:, 0] * x + t[:, 1] * y + t[:, 2] * z); D[:, 1] = .5 * (t[:, 0] * w + t[:, 1] * z - t[:, 2] * y)
    D[:, 2] = .5 * (-t[:, 0] * z + t[:, 1] * w + t[:, 2] * x); D[:, 3] = .5 * (t[:, 0] * y - t[:, 1] * x + t[:, 2] * w)
    piv = W.argmax(1); sg = np.sign(Q[piv] @ Q.T); sg[sg == 0] = 1; Ws = W * sg
    q = Ws @ Q; e = Ws @ D; n = np.linalg.norm(q, axis=1, keepdims=True); q /= n; e /= n
    u, r = q[:, 1:], q[:, :1]
    out = V + 2 * np.cross(u, np.cross(u, V) + r * V)
    return out + 2 * (r * e[:, 1:] - e[:, :1] * u + np.cross(u, e[:, 1:]))


def write_pc2(path, frames):
    with open(path, "wb") as f:
        f.write(b"POINTCACHE2\0" + struct.pack("<iiffi", 1, frames.shape[1], 0., 1., frames.shape[0])); f.write(frames.astype("<f4").tobytes())


def main(src="motion.npz"):
    z = np.load(f"{P.ROOT}/{src}"); q, act = z["q"], z["act"]; N = len(q)
    os.makedirs(f"{P.ROOT}/cache", exist_ok=True)
    # hand flatness: contact flag smoothed, anticipating the landing
    k = np.hanning(13); k /= k.sum(); pl = np.stack([np.convolve(np.pad(act[:, c].astype(float), 6, "edge"), k, "valid") for c in (0, 1)], 1)
    late = act[:, :2].astype(float)
    for j in range(1, 11): late[j:] = np.maximum(late[j:], act[:-j, :2] * (1 if j < 7 else (11 - j) / 5))      # fingers peel off last
    pl = np.maximum(pl, late)
    qs, ps = [], []
    for i in range(PRE):                                      # settle-in from rest pose
        w = min(i / (PRE * .75), 1); w = w * w * (3 - 2 * w); dq = np.zeros(m.nv); mujoco.mj_differentiatePos(m, dq, 1., m.qpos0, q[0])
        qq = m.qpos0.copy(); mujoco.mj_integratePos(m, qq, dq, w); qs.append(qq); ps.append((0, 0))
    qs += list(q); ps += list(pl)
    parts = ["body", "suit", "shoes", "eyes", "brows", "lashes", "teeth", "hair"]
    out = {p: np.zeros((len(qs), len(C[p + "_v"]), 3), np.float32) for p in parts}; head = np.zeros((len(qs), 3, 4))
    ih = names.index("head"); arrs = {p: (C[p + "_v"], C[p + "_w"].astype(float)) for p in parts}
    for i, (qq, p) in enumerate(zip(qs, ps)):
        R, T = bone_transforms(qq, p); head[i] = np.hstack([R[ih], T[ih][:, None]])
        for n, (V, W) in arrs.items():
            out[n][i] = .35 * lbs(V, W, R, T) + .65 * dqs(V, W, R, T) if n in ("body", "suit") else lbs(V, W, R, T)
            if i >= PRE and n in ("body", "shoes"): zc = out[n][i][:, 2]; lo = zc < .0008; zc[lo] = .0008 + (zc[lo] - .0008) * .02      # flesh / rubber flattens on the floor
    for n in parts: write_pc2(f"{P.ROOT}/cache/{n}.pc2", out[n])
    np.savez(f"{P.ROOT}/cache/meta.npz", head=head, pre=PRE, n=len(qs), times=z["times"])
    com = []
    for x in q: d.qpos[:] = x; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); com.append(d.subtree_com[0].copy())
    np.save(f"{P.ROOT}/cache/com.npy", np.array(com))
    b = out["body"][PRE:]; print("frames", len(qs), "lowest body vertex", b[..., 2].min(), "lowest shoe", out["shoes"][PRE:, :, 2].min())


if __name__ == "__main__": main(*sys.argv[1:])
