"""Articulated rigid-body model of the b-boy, generated from the character's own skeleton.

All body frames are world-aligned in the rest pose, so a body's xmat *is* the rotation
that the skinning needs.  Segment masses: de Leva (1996), male.
"""
import os
import numpy as np, mujoco

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build")
MASS = 68.0
C = np.load(f"{ROOT}/char.npz", allow_pickle=True)
_names = list(C["bone_names"])
H = lambda b: C["heads"][_names.index(b)]
Tl = lambda b: C["tails"][_names.index(b)]

unit = lambda v: v / np.linalg.norm(v)
elbow_axis, elbow0, palm_n, palm_c, palm_fwd = {}, {}, {}, {}, {}
for s in "LR":
    u, f = unit(H(f"lowerarm01.{s}") - H(f"upperarm01.{s}")), unit(H(f"wrist.{s}") - H(f"lowerarm01.{s}"))
    elbow_axis[s] = unit(np.cross(u, f))            # +angle = flexion
    elbow0[s] = np.arccos(u @ f)                    # flexion already present in the rest pose
    a, b = H(f"finger2-1.{s}") - H(f"wrist.{s}"), H(f"finger5-1.{s}") - H(f"wrist.{s}")
    n = unit(np.cross(a, b)) * (1 if s == "L" else -1)
    palm_n[s] = n
    mid = (H(f"finger2-1.{s}") + H(f"finger5-1.{s}") + H(f"finger3-1.{s}")) / 3
    palm_fwd[s] = unit(mid - H(f"wrist.{s}"))
    palm_c[s] = H(f"wrist.{s}") * .45 + mid * .55
# make sure the normals point out of the palm (away from the back of the hand): use mesh
V, W = C["body_v"], C["body_w"]
for s in "LR":
    hand_bones = [i for i, n in enumerate(_names) if n.endswith("." + s) and (n.startswith("metacarpal") or n == f"wrist.{s}")]
    hv = V[W[:, hand_bones].sum(1) > .7]
    curl = (H(f"finger3-3.{s}") - H(f"finger3-1.{s}")) @ palm_n[s]
    if curl < 0: palm_n[s] = -palm_n[s]            # fingers curl towards the palm
    near = hv[np.linalg.norm(np.cross(hv - palm_c[s], palm_n[s]), axis=1) < .03]
    palm_c[s] = palm_c[s] + palm_n[s] * ((near - palm_c[s]) @ palm_n[s]).max()

BALL = {}


def xml():
    o = ['<mujoco><compiler angle="radian" inertiafromgeom="true"/><option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>',
         '<default><geom contype="0" conaffinity="0"/><joint armature="0.005"/></default><worldbody>',
         '<geom name="floor" type="plane" size="20 20 .1" contype="1" conaffinity="2" friction="0.9 0.02 0.001"/>']
    v3 = lambda v: " ".join("%.5f" % x for x in v)

    def body(name, at, parent_at, joints, geoms, kids, depth=0):
        o.append(f'<body name="{name}" pos="{v3(at - parent_at)}">')
        for j in joints: o.append(j)
        for g in geoms: o.append(g(at))
        for k in kids: body(*k[:1], k[1], at, *k[2:])
        o.append("</body>")

    m = lambda pct: MASS * pct / 100
    ball = lambda n: f'<joint name="{n}" type="ball"/>'
    hinge = lambda n, ax: f'<joint name="{n}" type="hinge" axis="{v3(ax)}"/>'
    cap = lambda a, b, r, ms, nm="": lambda at: f'<geom {nm} type="capsule" fromto="{v3(a - at)} {v3(b - at)}" size="{r}" mass="{ms:.4f}"/>'
    ell = lambda c, sz, ms: lambda at: f'<geom type="ellipsoid" pos="{v3(c - at)}" size="{v3(sz)}" mass="{ms:.4f}"/>'
    sph = lambda c, r, nm: lambda at: f'<geom name="{nm}" type="sphere" pos="{v3(c - at)}" size="{r}" mass="0.0001" contype="2" conaffinity="1" friction="0.9 0.02 0.001"/>'
    site = lambda c, nm: lambda at: f'<site name="{nm}" pos="{v3(c - at)}"/>'

    def arm(s):
        w = H(f"wrist.{s}"); side = unit(np.cross(palm_n[s], palm_fwd[s])); r = .012
        pads = [sph(palm_c[s] - palm_n[s] * r + palm_fwd[s] * dx + side * dy, r, f"pad{s}{i}")
                for i, (dx, dy) in enumerate([(-.05, -.03), (-.05, .03), (.05, -.04), (.05, .04)])]
        tip = palm_c[s] + palm_fwd[s] * .05
        hand = (f"hand{s}", w, [ball(f"wrist{s}")], [cap(w, tip, .025, m(.61)), site(palm_c[s], f"palm{s}"), site(palm_c[s] + palm_fwd[s] * .115, f"tip{s}")] + pads, [])
        el = H(f"lowerarm01.{s}"); mid = (el * .7 + w * .3)
        fore2 = (f"fore2{s}", mid, [hinge(f"pron{s}", unit(w - el))], [cap(mid, w, .032, m(1.62 * .55))], [hand])
        fore = (f"fore{s}", el, [hinge(f"elbow{s}", elbow_axis[s])], [cap(el, mid, .042, m(1.62 * .45))], [fore2])
        sh = H(f"upperarm01.{s}")
        upper = (f"uarm{s}", sh, [ball(f"shoulder{s}")], [cap(sh, el, .05, m(2.71))], [fore])
        cl = H(f"clavicle.{s}")
        return (f"clav{s}", cl, [ball(f"clavicle{s}")], [cap(cl * .4 + sh * .6, sh, .05, m(1.6))], [upper])

    def leg(s):
        hp, kn, an = H(f"upperleg01.{s}"), H(f"lowerleg01.{s}"), H(f"foot.{s}")
        toe = Tl(f"toe2-3.{s}"); heel = an + np.array([0, .06, 0]); sole = C["shoes_v"][:, 2].min() + .003      # sneaker sole
        fp = [np.array([an[0], an[1] + .05, sole + .012]), np.array([toe[0] + .03 * (1 if s == "L" else -1), toe[1] + .05, sole + .012]),
              np.array([toe[0] - .035 * (1 if s == "L" else -1), toe[1] + .04, sole + .012])]
        foot = (f"foot{s}", an, [ball(f"ankle{s}")],
                [cap(heel * [1, 1, 0] + [0, 0, .045], toe * [1, 1, 0] + [0, .03, .035], .035, m(1.37))]
                + [sph(p, .012, f"sole{s}{i}") for i, p in enumerate(fp)]
                + [site(np.array([an[0], an[1] - .06, sole]), f"foot{s}"), site(np.array([toe[0], toe[1], sole + .02]), f"toe{s}"), site(np.array([an[0], an[1] + .06, sole + .01]), f"heel{s}")], [])
        shank = (f"shank{s}", kn, [hinge(f"knee{s}", np.array([1., 0, 0]))], [cap(kn, an, .048, m(4.33))], [foot])
        return (f"thigh{s}", hp, [ball(f"hip{s}")], [cap(hp, kn, .072, m(14.16))], [shank])

    root, l3, t10, nk = H("root"), H("spine04"), H("spine02"), H("neck01")
    pel = (H("upperleg01.L") + H("upperleg01.R")) / 2; hd = H("head")
    head = ("head", nk, [ball("neck")], [ell(hd + [0, -.01, .09], [.075, .095, .115], m(5.9)), cap(nk, hd, .055, m(1.04)),
                                         site(hd + np.array([0, 0, .23]), "crown"), site(hd + np.array([0, -.12, .1]), "face"),
                                         site(hd + np.array([0, .1, .12]), "occiput")], [])
    c = lambda b, dy=0: H(b) * [0, 1, 1] + [0, dy, 0]
    chest = ("chest", t10, [ball("spineU")], [ell((t10 + nk) / 2 + [0, -.0, -.01], [.155, .11, .16], m(15.96 + 8.0 - 3.2)), site((t10 + nk) / 2, "chestc")], [head, arm("L"), arm("R")])
    abd = ("abdomen", l3, [ball("spineL")], [ell((l3 + t10) / 2, [.14, .1, .11], m(16.33 - 6.0))], [chest])
    # thighs' de Leva mass already excludes the pelvis block
    o.append(f'<body name="pelvis" pos="{v3(root)}"><freejoint name="root"/>')
    o.append(ell(pel + [0, .01, .05], [.155, .105, .1], m(11.17 - 2.0 + 0.0))(root)); o.append(site(pel, "pelvisc")(root))
    for k in (abd, leg("L"), leg("R")): body(k[0], k[1], root, *k[2:])
    o.append("</body></worldbody><actuator>")
    o.append("</actuator></mujoco>")
    return "\n".join(o)


def load():
    return mujoco.MjModel.from_xml_string(xml())


if __name__ == "__main__":
    m = load(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    print("nq", m.nq, "nv", m.nv, "mass", m.body_mass.sum(), "com", d.subtree_com[0])
    print("elbow0 deg", {k: np.degrees(v) for k, v in elbow0.items()}, "palm_n", palm_n, "fwd", palm_fwd)
    for i in range(m.njnt): print(m.joint(i).name, m.jnt_dofadr[i], end=" | ")
