"""Full routine: ready stance -> step & kick-in -> 5 airflares -> land on feet -> stand.  Writes build/motion.npz"""
import sys, numpy as np, mujoco
from choreo import *
from trajopt import Problem

dt, T, REPS = 1 / 60, .95, 5
t_step, t_stepped, t_kick, tE = .55, .90, 1.08, 1.32      # right foot steps, lands, left foot leaves, right hand plants
tX = tE + REPS * T                                        # last right-hand landing
t_footL, t_footR, t_hands_up, t_stand, t_end = tX + .56, tX + .60, tX + .92, tX + 1.65, tX + 2.35
N = int(round(t_end / dt)) + 1
tt = np.arange(N) * dt
rng = np.random.default_rng(7)
var = rng.normal(size=(REPS + 1, 4))                      # human variation from rep to rep

ph = lambda t: (t - tE) / T
S_of = lambda p: (4 + 16.5 * np.clip(p, 0, REPS + .3)) * D2R             # lean direction drifts -> travels on an arc
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def yaw_of(p):
    k = np.floor(p); x = p - k
    return (np.interp(x, [0, .68, 1.], [-125, 118, 235]) + 360 * k) * D2R


def air_pose(p):
    x = p % 1; k = int(np.clip(np.floor(p), 0, REPS)); c = np.cos(yaw_of(p))
    air = sm((x - .64) / .10) * sm((1 - x) / .10)
    fx = 24 + 20 * c + 3 * var[k, 0]; ab = 53 + 3 * var[k, 1]
    return pose(legs=[(ab, fx), (ab, fx)], arms=[(172 - 34 * air, 24 * air)] * 2, elbows=(7 + 38 * air,) * 2,
                knees=(5, 5), ankle=(35, 35), neck=(-28, 0, 0), clav=(28, 28), ext=(22, 22))


crouch = pose(legs=[(12, 22), (12, 22)], arms=[(24, 34), (24, 34)], elbows=(58, 58), knees=(38, 38), ankle=(-18, -18), clav=(0, 0), ext=(12, 12), spine=(16, 0, 0))
ready = pose(legs=[(8, 5), (8, 5)], arms=[(13, 14), (13, 14)], elbows=(26, 26), knees=(12, 12), ankle=(-6, -6), clav=(0, 0), ext=(12, 12), spine=(6, 0, 0))
load = pose(legs=[(20, 25), (24, 35)], arms=[(95, 35), (105, 25)], elbows=(35, 25), knees=(35, 45), ankle=(-12, -14), clav=(10, 12), ext=(20, 25), spine=(8, -8, -12))
kick = pose(legs=[(48, 0), (30, 70)], arms=[(140, 20), (165, 10)], elbows=(20, 8), knees=(12, 40), ankle=(25, 0), clav=(22, 28), ext=(20, 25), neck=(-15, 0, 0))
pike = pose(legs=[(18, 85), (18, 85)], arms=[(160, 10)] * 2, elbows=(10, 10), knees=(40, 40), ankle=(-5, -5), clav=(24, 24), ext=(15, 15), neck=(-25, 0, 0))
squat = pose(legs=[(16, 112), (16, 112)], arms=[(120, 40)] * 2, elbows=(20, 20), knees=(95, 95), ankle=(-25, -25), clav=(10, 10), ext=(18, 18), neck=(-25, 0, 0), spine=(25, 0, 0))
stand = pose(legs=[(9, 3), (9, 3)], arms=[(18, 14), (18, 14)], elbows=(30, 30), knees=(6, 6), ankle=(-3, -3), ext=(14, 14), neck=(4, 0, 0))


def keyed(t, keys):
    """keys: [(time, value)], smooth interpolation; value may be a posture dict or float"""
    if t <= keys[0][0]: return keys[0][1]
    for (a, va), (b, vb) in zip(keys, keys[1:]):
        if t <= b:
            w = sm((t - a) / (b - a)); return blend(va, vb, w) if isinstance(va, dict) else va * (1 - w) + vb * w
    return keys[-1][1]


S = Style(N); act = np.zeros((N, 4), bool)
S.min_head[:] = .10
for i, t in enumerate(tt):
    p = ph(t); x = p % 1; k = int(np.floor(p))
    # ---- contact schedule
    if t >= tE and k < REPS + 1:
        v = var[min(max(k, 0), REPS)]
        act[i, 1] = x < (.42 if k else .46); act[i, 0] = .19 + .01 * v[2] < x < .69
    if t >= tX: act[i, 1] = t < t_hands_up - .05; act[i, 0] = tX + .18 < t < t_hands_up
    act[i, 2] = t < t_kick or t >= t_footL
    act[i, 3] = t < t_step or t_stepped <= t < tE + .20 or t >= t_footR
    # ---- trunk
    lean_air = 46 + 8 * np.cos((x - .84) * 2 * np.pi) + 2 * var[min(max(k, 0), REPS), 3]
    lean = lean_air
    if p < .45: lean = keyed(t, [(.45, 176.), (t_stepped, 160.), (tE, 92.), (tE + .45 * T, lean_air)])
    if t > tX + .15: lean = keyed(t, [(tX + .15, lean_air), (t_footR, 82.), (t_hands_up, 118.), (t_stand - .1, 178.)])
    yaw = yaw_of(p)
    if p < 0: yaw = keyed(t, [(.4, -100.), (tE, -125.)]) * D2R
    if t > tX: yaw = 2 * np.pi * REPS + keyed(t, [(tX, -125.), (tX + .32, -28.), (t_footR, 0.), (t_end, 0.)]) * D2R
    S.chest[i] = trunk_inverted(yaw, lean * D2R, S_of(p)); S.wchest[i] = 1.5 if 0 < p < REPS + .3 else 2.5
    # ---- posture
    if p < .3: S.post[i] = keyed(t, [(.12, ready), (.42, crouch), (t_stepped, load), (tE + .05, kick), (tE + .3 * T, air_pose(.3))])
    elif t > tX + .2: S.post[i] = keyed(t, [(tX + .2, air_pose(REPS + .2)), (t_footR, pike), (t_hands_up, squat), (t_stand, stand), (t_end, pose(legs=[(9, 2), (9, 2)], arms=[(11, 14), (11, 14)], elbows=(24, 24), knees=(4, 4), ankle=(-2, -2), ext=(14, 14), spine=(-5, 0, 0), neck=(-4, 0, 0)))])
    else: S.post[i] = air_pose(p)
    S.wpost[i] = 1.0 if 0 < p < REPS + .2 else (1.6 if .5 < t < t_stand - .1 else 3.5)
    # ---- centre of mass: weak guidance only (vertical left to physics while on the hands)
    s = S_of(p); u = np.array([np.cos(s), np.sin(s)])
    if t < tE:
        cx = keyed(t, [(.45, 1.32), (t_stepped + .05, 1.0), (tE, .52)]); S.root[i] = np.array([cx, 0, .95]); S.wroot[i] = [1.2, 1.2, 0]
    elif t < tX + .3: S.root[i] = np.array([.10 * u[0], .10 * u[1], 1.0]); S.wroot[i] = [.25, .25, .15]
    else:
        r = keyed(t, [(tX + .3, .12), (t_footR, .35), (t_stand, .72)]); S.root[i] = np.array([r * u[0], r * u[1], .95]); S.wroot[i] = [1., 1., 0]
for i, t in enumerate(tt):      # starting foot marks
    if t < t_kick: S.contact_pos[(i, 2)] = (np.array([1.52, -.02]), 4.)
    if t < t_step: S.contact_pos[(i, 3)] = (np.array([1.12, .02]), 4.)
    elif t_stepped <= t < tE + .2: S.contact_pos[(i, 3)] = (np.array([.72, -.05]), 1.)
s = S_of(REPS + .3); u = np.array([np.cos(s), np.sin(s)]); left = np.array([u[1], -u[0]])
for i, t in enumerate(tt):      # landing marks: hip-width stance
    if t >= t_footL: S.contact_pos[(i, 2)] = (u * .74 + left * .21, 2.5)
    if t >= t_footR: S.contact_pos[(i, 3)] = (u * .74 - left * .21, 2.5)
S.finish()

q = np.tile(m.qpos0, (N, 1)); d = mujoco.MjData(m)
for i in range(N):
    q[i] = S.quat[i]; quat = np.zeros(4); mujoco.mju_mat2Quat(quat, S.chest[i].ravel().copy()); q[i, 3:7] = quat
    if i and q[i, 3:7] @ q[i - 1, 3:7] < 0: q[i, 3:7] *= -1
    q[i, :3] = 0; d.qpos[:] = q[i]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    q[i, :2] += S.root[i][:2] - d.subtree_com[0][:2]
    z = [d.site_xpos[sid[c]][2] for c, a in zip(CONTACTS, act[i]) if a]
    q[i, 2] += -min(z) if z else 1.0 - d.subtree_com[0][2]
f = np.zeros((N, 24))
for i in range(N):
    k = max(act[i].sum(), 1)
    for c in range(4):
        if act[i, c]: f[i, 6 * c + 2] = 6.7 / k

pr = Problem(m, N, dt, act, make_residual(S), tau_max)
pr.w_fsm = .16
stages = ((.03, 25), (.2, 25), (1., 60))
if "warm" in sys.argv:
    z = np.load(P.ROOT + "/motion.npz"); q, f = z["q"], z["f"]; stages = ((.3, 20), (1., 40))
for w, it in stages:
    pr.w_dyn = w; print("w_dyn", w); q, f, c = pr.solve(q, f, iters=it, lam=1., tol=2e-4)
R = pr.report(q, f)
print("external root residual: force max %.2f N, moment max %.2f Nm" % (np.abs(R[:, :3]).max(), np.abs(R[:, 3:6]).max()))
print("torque ratio", {n: round(float((np.abs(R[:, a:a + (3 if ty == 1 else 1)]) / tau_max[a]).max()), 2) for n, (ty, _, a) in jadr.items() if n != "root"})
fz = f.reshape(N, 4, 6)[:, :, 2] * 100; print("peak Fz [N]", fz.max(0).round())
np.savez(P.ROOT + "/motion.npz", q=q, f=f, act=act, dt=dt, tau=R, times=np.array([tE, T, tX, t_end]))
