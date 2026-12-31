"""Whole-body physics trajectory optimisation (sparse Gauss-Newton / Levenberg-Marquardt).

Unknowns at every knot: full body configuration (51 dof) + contact wrench of each hand/foot.
The motion has to satisfy   M(q) qacc + bias(q,qvel) = tau + sum J_c^T f_c
with *zero* force on the six root coordinates: the only things that may accelerate the body
are gravity, friction-limited contact forces and muscle torques within human strength.
"""
import numpy as np, mujoco, time, copy
from concurrent.futures import ThreadPoolExecutor
from scipy.linalg import cholesky_banded, cho_solve_banded

CONTACTS = ["palmL", "palmR", "footL", "footR"]
FS = 100.0      # force unit [N], moment unit is FS*0.1 [Nm]
MS = 10.0

skew = lambda v: np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def expm(w):
    th = np.linalg.norm(w)
    if th < 1e-9: return np.eye(3) + skew(w)
    k = skew(w / th)
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k


def logm(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    if q[0] < 0: q = -q
    v = np.zeros(3); mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def Jrinv(w):
    th = np.linalg.norm(w); K = skew(w)
    if th < 1e-6: return np.eye(3) + K / 2
    return np.eye(3) + K / 2 + (1 / th**2 - (1 + np.cos(th)) / (2 * th * np.sin(th))) * K @ K


class Problem:
    def __init__(s, model, N, dt, active, residuals, tau_max, mu=0.8, w_dyn=1.0, cop=(.045, .09)):
        """active: [N,4] bool contact schedule. residuals(prob,t,d,add): user kinematic terms."""
        s.m, s.N, s.dt, s.active, s.res, s.mu, s.w_dyn = model, N, dt, active, residuals, mu, w_dyn
        s.nv = model.nv; s.nb = s.nv + 24; s.tau_max = tau_max; s.cop = cop
        s.mi = copy.deepcopy(model)
        s.mi.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        s.sid = [model.site(c).id for c in CONTACTS]
        s.balls = [(model.jnt_qposadr[j], model.jnt_dofadr[j]) for j in range(model.njnt) if model.jnt_type[j] == 1]
        s.balls.append((3, 3))
        s.pool = ThreadPoolExecutor(4); s.tls = [mujoco.MjData(s.mi) for _ in range(4)]
        s.w_tau, s.w_acc, s.w_fsm = 0.25, 0.004, 0.10
        s.w_pivot = 9.0

    # -- velocities ---------------------------------------------------------------
    def vel(s, q0, q1, jac=True):
        v = np.zeros(s.nv); mujoco.mj_differentiatePos(s.m, v, s.dt, q0, q1)
        if not jac: return v
        A0, A1 = -np.eye(s.nv) / s.dt, np.eye(s.nv) / s.dt
        for _, a in s.balls:
            w = v[a:a + 3] * s.dt
            A1[a:a + 3, a:a + 3] = Jrinv(w) / s.dt; A0[a:a + 3, a:a + 3] = -Jrinv(-w) / s.dt
        return v, A0, A1

    def gen_contact(s, d, f, act):
        """generalised force of the contact wrenches + jacobians (jacp, jacr)"""
        out = np.zeros(s.nv); J = {}
        for c in np.where(act)[0]:
            jp, jr = np.zeros((3, s.nv)), np.zeros((3, s.nv))
            mujoco.mj_jacSite(s.m, d, jp, jr, s.sid[c])
            out += jp.T @ f[6 * c:6 * c + 3] * FS + jr.T @ f[6 * c + 3:6 * c + 6] * MS
            J[c] = (jp, jr)
        return out, J

    def knot(s, args):
        """all residuals centred at knot t; returns list of (r, {knot: J})"""
        t, q, f, want_jac, d = args
        m, nv, nb, N, dt = s.mi, s.nv, s.nb, s.N, s.dt
        out = []

        def add(r, J, w=1.0):   # J: {knot offset: matrix [k, nb or nv]}
            r = np.atleast_1d(np.asarray(r, float)) * w
            if not want_jac: out.append((r, None)); return
            JJ = {}
            for k, M in J.items():
                M = np.atleast_2d(M)
                if M.shape[1] == nv: M = np.hstack([M, np.zeros((M.shape[0], 24))])
                JJ[t + k] = M * (w[:, None] if np.ndim(w) else w)
            out.append((r, JJ))

        d.qpos[:] = q[t]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        s.res(s, t, d, q, add)
        act = s.active[t]
        # --- contact kinematics
        for c in range(4):
            z = d.site_xpos[s.sid[c]].copy()
            jp, jr = np.zeros((3, nv)), np.zeros((3, nv)); mujoco.mj_jacSite(m, d, jp, jr, s.sid[c])
            F = np.zeros((6, nb)); F[:, nv + 6 * c:nv + 6 * c + 6] = np.eye(6)
            fc = f[t, 6 * c:6 * c + 6]
            if act[c]:
                add(z[2], {0: jp[2:3]}, 200.)
                if t + 1 < N and s.active[t + 1][c]:
                    d2 = d  # position difference to next knot (stick)
                    q2 = q[t + 1]; save = d.qpos.copy(); Rt = d.site_xmat[s.sid[c]].reshape(3, 3).copy()
                    d.qpos[:] = q2; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
                    Rn = d.site_xmat[s.sid[c]].reshape(3, 3).copy()
                    jn, jrn = np.zeros((3, nv)), np.zeros((3, nv)); mujoco.mj_jacSite(m, d, jn, jrn, s.sid[c]); zn = d.site_xpos[s.sid[c]].copy()
                    d.qpos[:] = save; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
                    add((zn - z)[:2], {0: -jp[:2], 1: jn[:2]}, 400.)
                    # skin friction resists pivoting on the planted palm / sole
                    add([logm(Rn @ Rt.T)[2]], {0: -jr[2:3], 1: jrn[2:3]}, s.w_pivot)
                # friction cone / unilateral / centre of pressure (one-sided)
                rows, vals = [], []
                hand = c < 2; cp = s.cop[0] if hand else s.cop[1]
                mm = s.mu * .7071
                for a, b in ((0, 1), (0, -1), (1, 1), (1, -1)):
                    g = b * fc[a] - mm * fc[2]
                    if g > 0: v = np.zeros(6); v[a] = b; v[2] = -mm; rows.append(v * 3); vals.append(g * 3)
                for a, b in ((3, 1), (3, -1), (4, 1), (4, -1), (5, 1), (5, -1)):
                    lim = (cp if a < 5 else .05) * FS / MS
                    g = b * fc[a] - lim * fc[2]
                    if g > 0: v = np.zeros(6); v[a] = b; v[2] = -lim; rows.append(v * 3); vals.append(g * 3)
                if fc[2] < 0.05: v = np.zeros(6); v[2] = 1; rows.append(v * 10); vals.append((fc[2] - .05) * 10)
                if rows: add(np.array(vals), {0: np.array(rows) @ F})
                add(fc, {0: F}, np.array([.01, .01, .005, .03, .03, .03]))
                if t + 1 < N:
                    # a wrench may only build up / fade out at a finite rate
                    fn = f[t + 1, 6 * c:6 * c + 6]
                    add(fn - fc, {0: -F, 1: F}, s.w_fsm)
                if t > 0 and not s.active[t - 1][c]: add(fc, {0: F}, .25)
                if t + 1 < N and not s.active[t + 1][c]: add(fc, {0: F}, .25)
            else:
                add(fc, {0: F}, 10.)
        # --- dynamics
        if 0 < t < N - 1:
            if want_jac:
                v0, A0, A1 = s.vel(q[t - 1], q[t]); v1, B1, B2 = s.vel(q[t], q[t + 1])
            else: v0, v1 = s.vel(q[t - 1], q[t], False), s.vel(q[t], q[t + 1], False)
            v, a = (v0 + v1) / 2, (v1 - v0) / dt
            g0, J = s.gen_contact(d, f[t], act)
            d.qpos[:] = q[t]; d.qvel[:] = v; d.qacc[:] = a
            mujoco.mj_inverse(m, d); tau = d.qfrc_inverse - g0
            w = np.empty(nv); w[:3] = s.w_dyn / 10.; w[3:6] = s.w_dyn / 4.; w[6:] = s.w_tau / s.tau_max[6:]
            over = np.where(np.abs(tau) > s.tau_max)[0]; over = over[over >= 6]
            JJ = {}
            if want_jac:
                Dq, Dv, Da = np.zeros((nv, nv)), np.zeros((nv, nv)), np.zeros((nv, nv))
                mujoco.mjd_inverseFD(m, d, 1e-6, 0, Dq, Dv, Da, None, None, None, None)
                Dq, Dv, Da = Dq.T, Dv.T, Da.T
                if act.any():     # d(J^T f)/dq by finite differences
                    e = np.zeros(nv); qq = np.zeros(m.nq)
                    for k in range(nv):
                        e[k] = 1; qq[:] = q[t]; mujoco.mj_integratePos(m, qq, e, 1e-6); e[k] = 0
                        d.qpos[:] = qq; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
                        Dq[:, k] -= (s.gen_contact(d, f[t], act)[0] - g0) / 1e-6
                P = Dv / 2 - Da / dt; Q = Dv / 2 + Da / dt
                JJ = {-1: np.hstack([P @ A0, np.zeros((nv, 24))]), 1: np.hstack([Q @ B2, np.zeros((nv, 24))])}
                M0 = np.hstack([Dq + P @ A1 + Q @ B1, np.zeros((nv, 24))])
                for c, (jp, jr) in J.items():
                    M0[:, nv + 6 * c:nv + 6 * c + 3] -= jp.T * FS; M0[:, nv + 6 * c + 3:nv + 6 * c + 6] -= jr.T * MS
                JJ[0] = M0
            add(tau, JJ, w)
            if len(over):
                add(tau[over] - np.sign(tau[over]) * s.tau_max[over], {k: M[over] for k, M in JJ.items()}, 4. / s.tau_max[over])
            # smoothness: joint accelerations
            wa = np.full(nv, s.w_acc); wa[:6] = s.w_acc * .3
            add(a, {-1: -A0 / dt, 0: (B1 - A1) / dt, 1: B2 / dt} if want_jac else {}, wa)
            if t + 2 < N:   # jerk, suppresses knot-to-knot chatter
                if want_jac: v2, C2, C3 = s.vel(q[t + 1], q[t + 2])
                else: v2 = s.vel(q[t + 1], q[t + 2], False)
                a2 = (v2 - v1) / dt
                add(a2 - a, {-1: A0 / dt, 0: -(B1 - A1) / dt - B1 / dt, 1: (C2 - B2) / dt - B2 / dt, 2: C3 / dt} if want_jac else {}, wa * 1.0)
        s.last_tau = None
        return out

    def run_all(s, q, f, jac):
        def job(k):
            d = s.tls[k]
            return [(t, s.knot((t, q, f, jac, d))) for t in range(k, s.N, 4)]
        res = [None] * s.N
        for part in s.pool.map(job, range(4)):
            for t, r in part: res[t] = r
        return res

    def cost(s, q, f):
        return sum(float(r @ r) for k in s.run_all(q, f, False) for r, _ in k)

    def solve(s, q, f, iters=40, lam=1e-1, tol=1e-4, verbose=True):
        n, N = s.nb, s.N; bw = 4 * n - 1
        q, f = q.copy(), f.copy(); best = None
        for it in range(iters):
            t0 = time.time(); res = s.run_all(q, f, True)
            AB = np.zeros((bw + 1, n * N)); g = np.zeros(n * N); c0 = 0.
            H = np.zeros((N, 4, n, n))
            for k in res:
                for r, J in k:
                    c0 += r @ r; ks = sorted(J)
                    for i, a in enumerate(ks):
                        g[a * n:(a + 1) * n] += J[a].T @ r
                        for b in ks[i:]: H[a, b - a] += J[a].T @ J[b]
            for a in range(N):
                for o in range(4):
                    if a + o >= N: continue
                    B = H[a, o]           # row a, col a+o  (upper)
                    for i in range(n):
                        cs = np.arange(i if o == 0 else 0, n)
                        col = (a + o) * n + cs; AB[bw + a * n + i - col, col] = B[i, cs]
            diag = AB[bw].copy(); ok = False
            for tr in range(8):
                M = AB.copy(); M[bw] = diag + lam * (1.0 + 0.02 * diag)
                try: dx = -cho_solve_banded((cholesky_banded(M, check_finite=False), False), g, check_finite=False).reshape(N, n)
                except np.linalg.LinAlgError: lam *= 10; continue
                sc = min(1., .5 / np.abs(dx[:, :s.nv]).max())
                q1 = q.copy()
                for t in range(N): mujoco.mj_integratePos(s.m, q1[t], dx[t, :s.nv] * sc, 1.)
                f1 = f + dx[:, s.nv:] * sc
                c1 = s.cost(q1, f1)
                if c1 < c0: ok = True; break
                lam = max(lam * 5, 1e-4)
            if not ok: break
            q, f = q1, f1; lam = max(lam / 4, 1e-6)
            if verbose: print(f"  it {it:3d} cost {c0:12.2f} -> {c1:12.2f} step {np.abs(dx[:, :s.nv]).max() * sc:.3f} lam {lam:.1e} {time.time() - t0:.1f}s", flush=True)
            if (c0 - c1) < tol * c0: break
        return q, f, c1 if ok else c0

    def report(s, q, f):
        """root residual force/moment, joint torque ratio"""
        d = s.tls[0]; R = np.zeros((s.N, s.nv))
        for t in range(1, s.N - 1):
            v0, v1 = s.vel(q[t - 1], q[t], False), s.vel(q[t], q[t + 1], False)
            d.qpos[:] = q[t]; mujoco.mj_kinematics(s.mi, d); mujoco.mj_comPos(s.mi, d)
            g0, _ = s.gen_contact(d, f[t], s.active[t])
            d.qvel[:] = (v0 + v1) / 2; d.qacc[:] = (v1 - v0) / s.dt; mujoco.mj_inverse(s.mi, d)
            R[t] = d.qfrc_inverse - g0
        return R
