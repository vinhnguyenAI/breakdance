"""Choreography -> style targets + contact schedule for the optimiser.

Direction: counter-clockwise from above. Each airflare: right hand lands, left hand lands,
right leaves, left pushes off, flight.
"""
import numpy as np, mujoco
import physmodel as P
from trajopt import expm, logm, skew, Jrinv, CONTACTS

m = P.load()
D2R = np.pi / 180
Rx = lambda a: expm(np.array([a, 0, 0.])); Ry = lambda a: expm(np.array([0, a, 0.])); Rz = lambda a: expm(np.array([0, 0, a]))
unit = P.unit
jadr = {m.joint(j).name: (m.jnt_type[j], m.jnt_qposadr[j], m.jnt_dofadr[j]) for j in range(m.njnt)}
bid = {m.body(b).name: b for b in range(m.nbody)}
sid = {m.site(i).name: i for i in range(m.nsite)}


def swing(a, b):
    a, b = unit(a), unit(b); c = np.cross(a, b); s = np.linalg.norm(c)
    return np.eye(3) if s < 1e-9 else expm(c / s * np.arctan2(s, a @ b))


thigh0 = {s: unit(P.H(f"lowerleg01.{s}") - P.H(f"upperleg01.{s}")) for s in "LR"}
arm0 = {s: unit(P.H(f"lowerarm01.{s}") - P.H(f"upperarm01.{s}")) for s in "LR"}
knee_straight = -6.0 * D2R


def leg_dir(s, abd, flex):
    """direction of the thigh in pelvis frame"""
    x = 1 if s == "L" else -1
    d = np.array([x * np.sin(abd), 0, -np.cos(abd)])
    return Rx(-flex) @ d


def arm_dir(s, elev, fwd):
    """elev: 0 = down the side, 180deg = overhead (frontal plane); fwd: horizontal adduction to the front"""
    x = 1 if s == "L" else -1
    return Rz(-x * fwd) @ np.array([x * np.sin(elev), 0, -np.cos(elev)])


def pose(legs=None, arms=None, spine=(0, 0, 0), knees=(0, 0), elbows=(5, 5), neck=(0, 0, 0), ankle=(0, 0), clav=(0, 0),
         ext=(0, 0), atw=(0, 0), wrist=(0, 0)):
    """joint-space posture from anatomical angles (deg). returns dict joint -> rotvec/angle"""
    q = {}
    for i, s in enumerate("LR"):
        x = 1 if s == "L" else -1
        a, fl = legs[i]; dr = leg_dir(s, a * D2R, fl * D2R)
        q[f"hip{s}"] = logm(expm(dr * -x * ext[i] * D2R) @ swing(thigh0[s], dr))
        q[f"knee{s}"] = knee_straight + knees[i] * D2R
        q[f"ankle{s}"] = np.array([ankle[i] * D2R, 0, 0])
        e, fw = arms[i]; ad = arm_dir(s, e * D2R, fw * D2R)
        c = np.array([0, -x * clav[i] * D2R, 0]); q[f"clavicle{s}"] = c
        # go up through the frontal plane, so that the twist stays anatomical
        mid = arm_dir(s, 90 * D2R, 0) if e > 100 else ad
        Rw = expm(ad * x * atw[i] * D2R) @ swing(mid, ad) @ swing(arm0[s], mid)
        q[f"shoulder{s}"] = logm(expm(c).T @ Rw)
        q[f"elbow{s}"] = elbows[i] * D2R - P.elbow0[s]
        q[f"pron{s}"] = 0.; q[f"wrist{s}"] = np.array([0., 0, 0])
    sp = np.array(spine) * D2R
    q["spineL"] = sp * .45; q["spineU"] = sp * .55; q["neck"] = np.array(neck) * D2R
    return q


def set_joint(qpos, q):
    for k, v in q.items():
        ty, a, _ = jadr[k]
        if ty == 1:
            v = np.asarray(v, float); th = np.linalg.norm(v); quat = np.array([1., 0, 0, 0])
            if th > 1e-9: mujoco.mju_axisAngle2Quat(quat, v / th, th)
            qpos[a:a + 4] = quat
        else: qpos[a] = v


def blend(a, b, w):
    out = {}
    for k in a:
        if np.ndim(a[k]) == 0: out[k] = a[k] * (1 - w) + b[k] * w
        else: out[k] = logm(expm(a[k]) @ expm(w * logm(expm(a[k]).T @ expm(b[k]))))
    return out


def trunk_inverted(yaw, tilt, S):
    """body upside down, chest azimuth (before tilting) = S + yaw, feet leaning by tilt towards azimuth S"""
    ax = np.array([-np.sin(S), np.cos(S), 0])            # z x S
    return expm(ax * tilt) @ Rz(S + yaw - np.pi / 2) @ Rx(np.pi)


tau_max = np.full(m.nv, 1e9)
for k, v in dict(spine=260, neck=60, clavicle=220, shoulder=170, elbow=110, pron=45, wrist=70, hip=260, knee=240, ankle=160).items():
    for n, (ty, _, dof) in jadr.items():
        if n.startswith(k): tau_max[dof:dof + (3 if ty == 1 else 1)] = v

# posture regularisation weights (1/rad)
wj = dict(spineL=1.5, spineU=1.5, neck=.8, clavicle=1.2, shoulder=.35, elbow=.6, pron=.35, wrist=.35, hip=1.0, knee=2.0, ankle=.8)
wjoint = np.zeros(m.nv)
for n, (ty, _, dof) in jadr.items():
    for k, v in wj.items():
        if n.startswith(k): wjoint[dof:dof + (3 if ty == 1 else 1)] = v
hinges = [(n, a, dof) for n, (ty, a, dof) in jadr.items() if ty == 3]
limits = {"elbow": (2, 150), "pron": (-85, 85), "knee": (0, 145)}
lim = {}
for n, a, dof in hinges:
    k = n[:-1]; lo, hi = (np.array(limits[k]) * D2R)
    off = -P.elbow0[n[-1]] if k == "elbow" else (knee_straight if k == "knee" else 0)
    lim[n] = (a, dof, lo + off, hi + off)
ball_lim = {"wrist": 88, "clavicle": 40, "neck": 65, "spineL": 32, "spineU": 32, "ankle": 50}


class Style:
    """per-knot targets"""
    def __init__(s, N):
        s.N = N; s.post = [None] * N; s.wpost = np.ones(N)
        s.chest = [None] * N; s.wchest = np.full(N, 1.5)
        s.root = [None] * N; s.wroot = np.zeros((N, 3))
        s.contact_pos = {}                              # (t,c) -> xy, w
        s.palm_yaw = {}                                 # (t,c) -> direction, w
        s.clear = np.full(N, .02)
        s.min_head = np.full(N, .10); s.air = np.zeros((N, 4))
        s.look = [None] * N

    def finish(s):
        s.quat = np.zeros((s.N, m.nq))
        for t in range(s.N): set_joint(s.quat[t], s.post[t])
        return s


def make_residual(S):
    nv = m.nv
    jb = [(n, a, dof) for n, (ty, a, dof) in jadr.items() if ty == 1]

    def res(prob, t, d, q, add):
        mm = prob.mi
        # posture
        r = np.zeros(nv); J = np.zeros((nv, nv))
        for n, a, dof in jb:
            e = np.zeros(3); mujoco.mju_subQuat(e, q[t][a:a + 4], S.quat[t][a:a + 4]); r[dof:dof + 3] = e; J[dof:dof + 3, dof:dof + 3] = Jrinv(e)
            for k, L in ball_lim.items():
                if n.startswith(k):
                    w = np.zeros(3); mujoco.mju_quat2Vel(w, q[t][a:a + 4], 1.); th = np.linalg.norm(w)
                    if th > L * D2R:
                        j = np.zeros((1, nv)); j[0, dof:dof + 3] = w / th; add([th - L * D2R], {0: j}, 12.)
        for n, a, dof in hinges:
            r[dof] = q[t][a] - S.quat[t][a]; J[dof, dof] = 1
            _, _, lo, hi = lim[n]
            for g, sg in ((lo - q[t][a], -1), (q[t][a] - hi, 1)):
                if g > 0: j = np.zeros((1, nv)); j[0, dof] = sg; add([g], {0: j}, 15.)
        add(r[6:], {0: J[6:]}, wjoint[6:] * S.wpost[t])
        # trunk orientation
        if S.chest[t] is not None:
            b = bid["chest"]; R = d.xmat[b].reshape(3, 3); e = logm(R @ S.chest[t].T)
            jr = np.zeros((3, nv)); mujoco.mj_jacBody(mm, d, None, jr, b)
            add(e, {0: Jrinv(-e) @ jr}, S.wchest[t])
        if S.root[t] is not None:
            add(d.subtree_com[0] - S.root[t], {0: com_jac(mm, d)}, S.wroot[t])
        # contact placement and palm / sole orientation
        for c, name in enumerate(CONTACTS):
            si = sid[name]; b = m.site_bodyid[si]; R = d.xmat[b].reshape(3, 3)
            if (t, c) in S.contact_pos:
                xy, w = S.contact_pos[(t, c)]; jp = np.zeros((3, nv)); mujoco.mj_jacSite(mm, d, jp, None, si)
                add(d.site_xpos[si][:2] - xy, {0: jp[:2]}, w)
            act = prob.active[t, c]
            near = act or any(0 <= t + k < prob.N and prob.active[t + k, c] for k in (-3, -2, -1, 1, 2, 3, 4))
            if near:
                n0 = P.palm_n[name[-1]] if c < 2 else np.array([0, 0, -1.])
                nw = R @ n0; jr = np.zeros((3, nv)); mujoco.mj_jacBody(mm, d, None, jr, b)
                w = (6. if c < 2 else 8.) if act else 1.0
                if c >= 2 and S.wpost[t] < 0: w = 1.
                add(nw - np.array([0, 0, -1.]), {0: -skew(nw) @ jr}, w)
                if (t, c) in S.palm_yaw:
                    f0 = P.palm_fwd[name[-1]] if c < 2 else np.array([0, -1., 0])
                    fw = R @ f0; tgt, wy = S.palm_yaw[(t, c)]
                    add(fw[:2] - tgt, {0: (-skew(fw) @ jr)[:2]}, wy)
            if not act:
                hgt = S.clear[t] * (1 if not near else .3)
                for st in ([name, f"tip{name[-1]}"] if c < 2 else [name, f"toe{name[-1]}", f"heel{name[-1]}"]):
                    k = sid[st]; z = d.site_xpos[k][2]
                    if z < hgt:
                        jp = np.zeros((3, nv)); mujoco.mj_jacSite(mm, d, jp, None, k); add([z - hgt], {0: jp[2:3]}, 60.)
        for st, h in (("crown", S.min_head[t]), ("face", S.min_head[t]), ("occiput", S.min_head[t]), ("pelvisc", .16)):
            k = sid[st]; z = d.site_xpos[k][2]
            if z < h: jp = np.zeros((3, nv)); mujoco.mj_jacSite(mm, d, jp, None, k); add([z - h], {0: jp[2:3]}, 40.)
        # arms must not pass through head / each other / torso
        pairs = [("foreL", "head", .20), ("foreR", "head", .20), ("fore2L", "head", .19), ("fore2R", "head", .19), ("handL", "head", .2), ("handR", "head", .2),
                 ("handL", "handR", .27), ("fore2L", "fore2R", .13), ("foreL", "foreR", .14), ("foreL", "chest", .20), ("foreR", "chest", .20),
                 ("handL", "chest", .20), ("handR", "chest", .20), ("handL", "pelvis", .20), ("handR", "pelvis", .20),
                 ("footL", "footR", .16), ("shankL", "shankR", .15), ("handL", "footL", .2), ("handR", "footR", .2), ("handL", "footR", .2), ("handR", "footL", .2),
                 ("handL", "shankL", .2), ("handR", "shankR", .2), ("fore2L", "footL", .2), ("fore2R", "footR", .2)]
        for a, b, D in pairs:
            ia, ib = bid[a], bid[b]; v = d.xipos[ia] - d.xipos[ib]; L = np.linalg.norm(v)
            if L < D:
                ja, jb_ = np.zeros((3, nv)), np.zeros((3, nv)); mujoco.mj_jacBodyCom(mm, d, ja, None, ia); mujoco.mj_jacBodyCom(mm, d, jb_, None, ib)
                add([L - D], {0: (v / L)[None] @ (ja - jb_)}, 25.)
    return res


def com_jac(mm, d):
    j = np.zeros((3, m.nv)); mujoco.mj_jacSubtreeCom(mm, d, j, 1); return j
