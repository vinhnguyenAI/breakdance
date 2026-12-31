"""Independent physics audit of build/motion.npz (flight parabola, momentum, friction, slip, forward simulation)."""
import numpy as np, mujoco
import physmodel as P
from trajopt import logm
z = np.load(P.ROOT + "/motion.npz"); q, f, act, dt, tau = z["q"], z["f"], z["act"], float(z["dt"]), z["tau"]; tE, T, tX, _ = z["times"]
m = P.load(); d = mujoco.MjData(m); N = len(q); mg = m.body_mass.sum() * 9.81
S = np.zeros((N, 4, 3)); com = np.zeros((N, 3)); ang = np.zeros((N, 3)); yaw = np.zeros(N); sid = [m.site(c).id for c in ("palmL", "palmR", "footL", "footR")]
vel = np.zeros((N, m.nv))
for t in range(N):
    a, b = max(t - 1, 0), min(t + 1, N - 1); mujoco.mj_differentiatePos(m, vel[t], (b - a) * dt, q[a], q[b])
    d.qpos[:] = q[t]; d.qvel[:] = vel[t]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_comVel(m, d); mujoco.mj_subtreeVel(m, d)
    com[t] = d.subtree_com[0]; ang[t] = d.subtree_angmom[0]; S[t] = d.site_xpos[sid]
    R = d.xmat[m.body("chest").id].reshape(3, 3); yaw[t] = np.arctan2(R[1, 0] - R[0, 1], -(R[0, 0] - R[1, 1])) * 0
air = ~act.any(1); e = np.diff(np.r_[0, air, 0]); fl = list(zip(np.where(e == 1)[0], np.where(e == -1)[0]))
print("airborne phases:", len(fl))
for i, (a, b) in enumerate(fl):
    k = np.arange(a, b); g = 2 * np.polyfit(k * dt, com[k, 2], 2)[0]; L = ang[a + 1:b - 1]
    print(f" airflare {i+1}: flight {(b-a)*dt:.2f}s  COM accel {g:.2f} m/s2  angular momentum {np.linalg.norm(L.mean(0)):.1f} +- {np.linalg.norm(L - L.mean(0), axis=1).max():.2f} kg m2/s  hands up to {S[a:b,:2,2].min(1).max()*100:.0f} cm off the floor")
F = f.reshape(N, 4, 6); mu = np.hypot(F[..., 0], F[..., 1]) / np.maximum(F[..., 2], 1e-3); on = act & (F[..., 2] > .3)
print("friction coefficient needed: max %.2f, median %.2f" % (mu[on].max(), np.median(mu[on]))); print("peak single-hand load: %.2f x body weight" % (F[:, :2, 2].max() * 100 / mg))
sl = [np.ptp(S[a:b, c, :2], axis=0).max() for c in (0, 1) for a, b in zip(*[np.where(np.diff(np.r_[0, act[:, c], 0]) == s)[0] for s in (1, -1)])]; print("palm slip while planted: max %.1f mm" % (max(sl) * 1000))
# ---- forward simulation: MuJoCo integrates the whole routine once from t=0. The pelvis is free. Inputs: solved joint torques + joint servo
# (internal), solved contact wrenches + a small balance correction that may act *only through hands/feet that are on the floor*.
m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT); n = 32; h = m.opt.timestep = dt / n
w = 45.      # joint servo bandwidth [rad/s]
r = mujoco.MjData(m); d = mujoco.MjData(m); d.qpos[:] = q[0]; d.qvel[:] = vel[0]; Mt = m.body_mass.sum(); wb = 7.; dF, dM, eC, eR = [], [], [], []
sim = [q[0].copy()]
for s_ in range((N - 2) * n):
    t = s_ // n; a = (s_ % n) / n; lerp = lambda x: x[t] * (1 - a) + x[t + 1] * a
    dq = np.zeros(m.nv); mujoco.mj_differentiatePos(m, dq, 1., q[t], q[t + 1]); r.qpos[:] = q[t]; mujoco.mj_integratePos(m, r.qpos, dq, a); r.qvel[:] = lerp(vel)
    er = np.zeros(m.nv); mujoco.mj_differentiatePos(m, er, 1., d.qpos, r.qpos); qf = lerp(tau)
    for D in (r, d): mujoco.mj_fwdPosition(m, D); mujoco.mj_comVel(m, D); mujoco.mj_subtreeVel(m, D)
    # computed-torque servo: joints accelerate towards the plan, the pelvis is left unforced (Schur complement of the mass matrix)
    ac = w * w * er + 2 * w * (r.qvel - d.qvel); ac[:6] = 0; mujoco.mj_crb(m, d); mujoco.mj_factorM(m, d); y = np.zeros(m.nv); mujoco.mj_mulM(m, d, y, ac)
    Mr = np.zeros((6, m.nv))
    for k in range(6): u = np.zeros(m.nv); u[k] = 1; v_ = np.zeros(m.nv); mujoco.mj_mulM(m, d, v_, u); Mr[k] = v_
    qf = qf + y + Mr.T @ -np.linalg.solve(Mr[:, :6], y[:6]); qf[:6] = 0
    fc = lerp(f).reshape(4, 6) * [100, 100, 100, 10, 10, 10]; on = act[t] & act[t + 1]; g = np.zeros(m.nv); F0 = np.zeros(3); M0 = np.zeros(3)
    if on.any():
        F0 = Mt * (wb * wb * (r.subtree_com[0] - d.subtree_com[0]) + 2 * wb * (r.subtree_linvel[0] - d.subtree_linvel[0]))
        R0, R1 = d.xmat[1].reshape(3, 3), r.xmat[1].reshape(3, 3); mujoco.mj_crb(m, d); c_ = d.crb[1]; Ic = np.array([[c_[0], c_[3], c_[4]], [c_[3], c_[1], c_[5]], [c_[4], c_[5], c_[2]]])
        M0 = Ic @ logm(R1 @ R0.T) * wb * wb + 2 * wb * (r.subtree_angmom[0] - d.subtree_angmom[0])
    share = np.where(on, np.maximum(fc[:, 2], 1), 0); share = share / max(share.sum(), 1)
    ge = np.zeros(m.nv); gr = np.zeros(m.nv)
    for c in range(4):
        P_, B_ = d.site_xpos[sid[c]], m.site_bodyid[sid[c]]
        if np.abs(fc[c]).max() > 0: mujoco.mj_applyFT(m, d, fc[c, :3].copy(), fc[c, 3:].copy(), P_, B_, g); mujoco.mj_applyFT(m, r, fc[c, :3].copy(), fc[c, 3:].copy(), r.site_xpos[sid[c]], B_, gr)
        if share[c] > 0: mujoco.mj_applyFT(m, d, share[c] * F0, share[c] * (M0 - np.cross(P_ - d.subtree_com[0], F0)), P_, B_, ge)
    g[6:] = gr[6:]                               # joint torques compensate the contact load at the actual posture
    ge[6:] = 0                                   # the arm / leg muscles transmit the correction to the trunk (tau = -J^T w)
    d.qfrc_applied[:] = qf + g + ge; mujoco.mj_step(m, d)
    dF.append(np.linalg.norm(F0)); eC.append(np.linalg.norm(r.subtree_com[0] - d.subtree_com[0])); eR.append(np.linalg.norm(logm(r.xmat[1].reshape(3, 3) @ d.xmat[1].reshape(3, 3).T)))
    if s_ % n == n - 1: sim.append(d.qpos.copy())
dF, eC, eR = map(np.array, (dF, eC, eR))
print("forward simulation of the whole %.1f s routine (free pelvis, %d steps): COM error median %.1f cm / max %.1f cm, pelvis orientation median %.1f deg / max %.1f deg; balance correction through the contacts: median %.0f N, 95th percentile %.0f N" % ((N - 2) * dt, len(eC), np.median(eC) * 100, eC.max() * 100, np.degrees(np.median(eR)), np.degrees(eR.max()), np.median(dF), np.percentile(dF, 95)))
np.savez(P.ROOT + "/forward_sim.npz", q=np.array(sim), f=f, dt=dt)
