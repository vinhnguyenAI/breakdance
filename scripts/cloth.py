"""Cloth simulation (XPBD, small sub-steps) of the T-shirt and joggers around the moving body.
Stretch / shear / bending springs, gravity, quadratic air drag, body collision with Coulomb friction.
-> build/cache/{tee,pants}.pc2 + {tee,pants}_mesh.npz"""
import sys, time
import numpy as np, numba as nb
from scipy.spatial import cKDTree
from bl import *
import skin
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components

SUB = 24                       # sub-steps per 1/60 s


def garment(which):
    """subdivided garment + its purely skinned animation (used for the sewn-down parts)"""
    bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.render.fps = 60
    v, f, uv, fuv = C["suit_v"], C["suit_f"], C["suit_uv"], C["suit_fuv"]
    e = np.concatenate([f[:, [i, (i + 1) % 4]] for i in range(4)])
    lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2), directed=False)[1]
    keep = np.where(lab == (0 if which == "tee" else 1))[0]; re = -np.ones(len(v), int); re[keep] = np.arange(len(keep)); fm = lab[f[:, 0]] == lab[keep[0]]
    anim = read_pc2(f"{ROOT}/cache/suit.pc2")[:, keep].copy(); rest = v[keep]; z = rest[:, 2]
    if which == "tee":
        puff = np.clip((z - .96) / .06, 0, 1) * np.interp(z, [1.30, 1.42, 1.47], [1, .35, 0]) * .013
        puff = np.where(z < 1.06, np.interp(z, [.92, 1.02, 1.06], [-.007, -.006, .006]), puff); lev = 1      # tucked in
    else:
        puff = np.clip((1.01 - z) / .10, 0, 1) * np.clip((z - .08) / .07, 0, 1) * .030
        puff = np.maximum(puff, np.interp(z, [.93, .97, 1.05], [0, .011, .009])); lev = 2
    skin.write_pc2(f"{ROOT}/cache/{which}_in.pc2", anim)
    o = mesh(which, rest, re[f[fm]], uv, fuv[fm]); cached(o, f"{ROOT}/cache/{which}_in.pc2", 1, 1.)
    g = o.vertex_groups.new(name="puff")
    for i, x in enumerate(puff):
        g.add([i], float((x + .01) / .04), "REPLACE")
    dm = o.modifiers.new("puff", "DISPLACE"); dm.strength = .04; dm.mid_level = 0; dm.vertex_group = "puff"
    d2 = o.modifiers.new("base", "DISPLACE"); d2.strength = -.01; d2.mid_level = 0
    sb = o.modifiers.new("sub", "SUBSURF"); sb.levels = lev
    A = []
    for fr in range(1, len(anim) + 1):
        s.frame_set(fr); me = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        a = np.zeros(len(me.vertices) * 3, "f4"); me.vertices.foreach_get("co", a); A.append(a.reshape(-1, 3))
        if fr == 1:
            nl = len(me.loops); lv = np.zeros(nl, "i4"); me.loops.foreach_get("vertex_index", lv); u = np.zeros(nl * 2, "f4"); me.uv_layers[0].data.foreach_get("uv", u)
    F = lv.reshape(-1, 4); np.savez(f"{ROOT}/cache/{which}_mesh.npz", f=F, luv=u.reshape(-1, 4, 2), v=A[0])
    return np.array(A, "f8"), F


def springs(X, F):
    """structural, shear and bending distance constraints"""
    E = {}
    for q in F:
        for i in range(4): E.setdefault((min(q[i], q[(i + 1) % 4]), max(q[i], q[(i + 1) % 4])), []).append(q)
    st = np.array(list(E)); sh = np.concatenate([F[:, [0, 2]], F[:, [1, 3]]]); bd = []
    for (a, b), qs in E.items():
        if len(qs) == 2:
            for p in (a, b):          # the vertices on either side of the shared edge
                o = []
                for q in qs:
                    k = list(q).index(p); nb_ = [q[(k + 1) % 4], q[(k - 1) % 4]]; o.append(nb_[0] if nb_[0] not in (a, b) else nb_[1])
                bd.append((o[0], o[1]))
    bd = np.array(bd); I = np.concatenate([st, sh, bd])
    kind = np.concatenate([np.zeros(len(st), int), np.ones(len(sh), int), np.full(len(bd), 2)])
    p = np.random.default_rng(0).permutation(len(I)); I, kind = I[p], kind[p]
    return I, np.linalg.norm(X[I[:, 0]] - X[I[:, 1]], axis=1), kind


@nb.njit(fastmath=True, cache=True)
def substep(x, v, w, tgt, goal, I, L0, comp, h, bp, bn, bv, mu, thick, F, dens, wind):
    n = len(x); g = -9.81
    nrm = np.zeros((n, 3))
    for q in F:
        a, b = x[q[2]] - x[q[0]], x[q[3]] - x[q[1]]
        c0 = a[1] * b[2] - a[2] * b[1]; c1 = a[2] * b[0] - a[0] * b[2]; c2 = a[0] * b[1] - a[1] * b[0]
        for k in q: nrm[k, 0] += c0; nrm[k, 1] += c1; nrm[k, 2] += c2
    p = x.copy()
    for i in range(n):
        if w[i] == 0.: p[i] = tgt[i]; continue
        l = np.sqrt((nrm[i] ** 2).sum()) + 1e-12; u = nrm[i] / l
        vn = v[i] @ u; k = 1 - 1 / (1 + .5 * 1.2 * 1.3 / dens * abs(vn) * h)      # normal pressure drag
        v[i] -= u * vn * k; v[i] *= (1 - .15 * h); v[i, 2] += g * h
        p[i] = x[i] + v[i] * h
        if goal[i] > 0: p[i] += (tgt[i] - p[i]) * goal[i]
    for it in range(2):
        for k in range(len(I)):
            a, b = I[k, 0], I[k, 1]; wa, wb = w[a], w[b]
            if wa + wb == 0: continue
            d0 = p[a, 0] - p[b, 0]; d1 = p[a, 1] - p[b, 1]; d2 = p[a, 2] - p[b, 2]; l = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2) + 1e-12
            c = l - L0[k]
            s = c / (wa + wb + comp[k] / (h * h)) / l
            p[a, 0] -= wa * s * d0; p[a, 1] -= wa * s * d1; p[a, 2] -= wa * s * d2
            p[b, 0] += wb * s * d0; p[b, 1] += wb * s * d1; p[b, 2] += wb * s * d2
        for i in range(n):
            if w[i] == 0.: continue
            d = (p[i] - bp[i]) @ bn[i]
            if d < thick and d > -.09:
                dep = thick - d; p[i] += bn[i] * dep
                rel = (p[i] - x[i]) - bv[i] * h; rel = rel - bn[i] * (rel @ bn[i]); r = np.sqrt((rel ** 2).sum()) + 1e-12
                p[i] -= rel * min(1., mu * dep / r)
            if p[i, 2] < .004: p[i, 2] = .004
    for i in range(n): v[i] = (p[i] - x[i]) / h; x[i] = p[i]


def simulate(which):
    A, F = garment(which); n = A.shape[1]; X0 = A[0]; z = X0[:, 2]
    B = read_pc2(f"{ROOT}/cache/body.pc2"); W, names = C["body_w"], list(C["bone_names"]); bz = C["body_v"]
    isin = lambda keys: W[:, [i for i, b in enumerate(names) if b.startswith(keys)]].sum(1)
    if which == "tee":
        neck = np.linalg.norm(X0[:, :2] - [0, -.02], axis=1)
        pin = (z < 1.0) | ((z > 1.462) & (neck < .13)); goal = np.full(n, .0002); dens, stretch, bend = .16, 2e-6, 2e-2
        grp = [(np.ones(n, bool), isin(("lowerarm02", "wrist", "finger", "metacarpal", "lowerleg", "foot", "toe", "head")) < .3)]
    else:
        pin = (z > .995) | (z < .100); goal = np.full(n, .0002); dens, stretch, bend = .30, 1e-6, 4e-3
        ok = isin(("upperarm", "lowerarm", "wrist", "finger", "metacarpal", "head", "neck", "shoulder")) < .3
        L = X0[:, 0] > 0; grp = [(L, ok & (bz[:, 0] > -.015)), (~L, ok & (bz[:, 0] < .015))]
    w = np.where(pin, 0., 1.); I, L0, kind = springs(X0, F); comp = np.array([stretch, stretch * 40, bend])[kind]
    bf = C["body_f"]
    def normals(b):
        c = np.cross(b[bf[:, 2]] - b[bf[:, 0]], b[bf[:, 3]] - b[bf[:, 1]]); nn = np.zeros_like(b)
        for k in range(4): np.add.at(nn, bf[:, k], c)
        return nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12)
    x = X0.copy(); v = np.zeros_like(x); out = [x.copy()]; h = 1 / 60 / SUB; t0 = time.time(); worst = 0
    b0 = np.array(B[0], "f8"); n0 = normals(b0)
    for t in range(1, len(A)):
        b1 = np.array(B[t], "f8"); n1 = normals(b1); vel = (b1 - b0) * 60
        for s in range(SUB):
            a = (s + 1) / SUB; b = b0 + (b1 - b0) * a; nn = n0 + (n1 - n0) * a
            if s % 3 == 0: idx = np.zeros((n, 3), int); dist = np.zeros((n, 3))
            if s % 3 == 0:
                for mk, bm in grp:
                    sel = np.where(bm)[0]; D, J = cKDTree(b[sel]).query(x[mk], k=3, workers=4); idx[mk] = sel[J]; dist[mk] = D
                iw = 1 / (dist + 1e-4) ** 2; iw /= iw.sum(1, keepdims=True); iw = iw[..., None]
            bn = (nn[idx] * iw).sum(1); bn /= np.linalg.norm(bn, axis=1, keepdims=True) + 1e-12
            substep(x, v, w, A[t - 1] + (A[t] - A[t - 1]) * a, goal, I, L0, comp, h, (b[idx] * iw).sum(1), bn, (vel[idx] * iw).sum(1), .5, .005, F, dens, 0.)
        b0, n0 = b1, n1; o = x.copy()
        # waistband layering: skin < shirt < trousers
        zone = np.where((z < 1.075) if which == "tee" else (z > .955))[0]; D, J = cKDTree(b1).query(o[zone], k=4); iw2 = 1 / (D + 1e-4) ** 2; iw2 /= iw2.sum(1, keepdims=True)
        bn = (n1[J] * iw2[..., None]).sum(1); bn /= np.linalg.norm(bn, axis=1, keepdims=True); d = ((o[zone] - (b1[J] * iw2[..., None]).sum(1)) * bn).sum(1)
        if which == "tee": k = np.interp(z[zone], [1.045, 1.075], [1, 0]); o[zone] += bn * ((np.minimum(d, .0035) - d) * k)[:, None]
        else: k = np.interp(z[zone], [.955, .985], [0, 1]); o[zone] += bn * ((np.maximum(d, .0095) - d) * k)[:, None]
        out.append(o)
        st = np.linalg.norm(x[I[:, 0]] - x[I[:, 1]], axis=1)[kind == 0] / L0[kind == 0]; worst = max(worst, np.percentile(st, 99.5))
        if t % 60 == 0: print(which, t, "%.0fs" % (time.time() - t0), "p99.5 stretch %.2f" % worst, flush=True); worst = 0
    skin.write_pc2(f"{ROOT}/cache/{which}.pc2", np.array(out))


if __name__ == "__main__":
    for k in sys.argv[1:] or ("tee", "pants"): simulate(k)
