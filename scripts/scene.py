"""Final scene: character caches + loft environment + lights + camera. Cycles path tracing.
usage: scene.py OUTDIR first last step [WIDTH HEIGHT SPP] [cam=main|slow]"""
import sys, os, math, time
from bl import *
from mathutils import Vector, Matrix
from scipy.spatial import cKDTree

FPS = 30
rng = np.random.default_rng(3)


# ------------------------------------------------------------------ node helpers
class Mat:
    def __init__(s, name):
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.nt = s.m.node_tree; s.b = s.nt.nodes["Principled BSDF"]; s.out = s.nt.nodes["Material Output"]
    def n(s, t, inp=None, **props):
        x = s.nt.nodes.new("ShaderNode" + t)
        for k, v in props.items(): setattr(x, k, v)
        for k, v in (inp or {}).items(): s.set(x.inputs[k], v)
        return x
    def set(s, sock, v):
        if hasattr(v, "is_output"): s.nt.links.new(v, sock)
        elif hasattr(v, "outputs"): s.nt.links.new(v.outputs[0], sock)
        else: sock.default_value = v
    def p(s, **kw):
        for k, v in kw.items(): s.set(s.b.inputs[k.replace("_", " ")], v)
        return s
    def img(s, path, colorspace="sRGB", uv=None):
        i = bpy.data.images.load(path, check_existing=True); i.colorspace_settings.name = colorspace
        return s.n("TexImage", {"Vector": uv} if uv else None, image=i)
    def ramp(s, fac, stops):
        r = s.n("ValToRGB", {"Fac": fac}); e = r.color_ramp.elements
        while len(e) < len(stops): e.new(.5)
        for q, (pos, c) in zip(e, stops): q.position = pos; q.color = (*((c,) * 3 if np.isscalar(c) else c), 1)
        return r
    def math(s, op, a, b=0.):
        x = s.n("Math", operation=op); s.set(x.inputs[0], a); s.set(x.inputs[1], b); return x
    def mix(s, f, a, b, mode="MIX"):
        x = s.n("Mix", data_type="RGBA", blend_type=mode); s.set(x.inputs["Factor"], f)
        cols = [i for i in x.inputs if i.type == "RGBA"]
        for sk, v in zip(cols, (a, b)): s.set(sk, (*v, 1) if isinstance(v, tuple) and len(v) == 3 else v)
        return [o for o in x.outputs if o.type == "RGBA"][0]
    def bump(s, h, strength, dist, normal=None):
        x = s.n("Bump", {"Height": h, "Strength": strength, "Distance": dist})
        if normal: s.set(x.inputs["Normal"], normal)
        return x


def materials():
    M = {}
    # ---- skin
    s = Mat("skin"); t = s.img(MH + "skins/textures/young_lightskinned_male_diffuse2.png"); co = s.n("TexCoord").outputs["UV"]
    hs = s.n("HueSaturation", {"Saturation": 1.08, "Value": .74, "Color": t})
    pores = s.n("TexVoronoi", {"Vector": co, "Scale": 900.}); blot = s.n("TexNoise", {"Vector": co, "Scale": 60., "Detail": 6.})
    veins = s.n("TexNoise", {"Vector": co, "Scale": 220., "Detail": 4.})
    rough = s.ramp(blot, [(.35, .36), (.7, .55)])
    s.p(Base_Color=hs, Roughness=rough, Subsurface_Weight=.12, Subsurface_Radius=(1., .35, .18), Subsurface_Scale=.012, Specular_IOR_Level=.45, Coat_Weight=.10, Coat_Roughness=.28,
        Normal=s.bump(pores.outputs["Distance"], .10, .0006, s.bump(veins, .18, .001))); M["body"] = s.m
    # ---- eyes / brows / lashes / teeth
    s = Mat("eyes"); t = s.img(MH + "eyes/materials/brown_eye.png"); s.p(Base_Color=t, Alpha=t.outputs[1], Roughness=.08, Coat_Weight=1., Coat_Roughness=.02); M["eyes"] = s.m
    s = Mat("brows"); t = s.img(MH + "eyebrows/eyebrow001/eyebrow001.png"); s.p(Base_Color=(.02, .014, .01, 1), Alpha=t.outputs[1], Roughness=.6); M["brows"] = s.m
    s = Mat("lashes"); s.p(Base_Color=(.01, .008, .007, 1), Alpha=s.img(MH + "eyelashes/eyelashes02/eyelashes02.png").outputs[1]); M["lashes"] = s.m
    s = Mat("teeth"); s.p(Base_Color=(.7, .64, .55, 1), Roughness=.25); M["teeth"] = s.m
    # ---- sneakers
    s = Mat("shoes"); t = s.img(MH + "clothes/shoes06/shoes06_diffuse.png"); co = s.n("TexCoord").outputs["UV"]
    bw = s.n("RGBToBW", {"Color": t})
    s.p(Base_Color=t, Roughness=.62, Specular_IOR_Level=.4, Normal=s.bump(bw, .5, .002)); M["shoes"] = s.m
    # ---- T-shirt: heavy cotton jersey
    def fabric(name, col, col2, scale, sheen, rough=.92):
        s = Mat(name); co = s.n("Attribute", attribute_name="rest").outputs["Vector"]
        w1 = s.n("TexWave", {"Vector": co, "Scale": scale, "Distortion": 1.2, "Detail": 2., "Detail Scale": 3.}, bands_direction="X")
        w2 = s.n("TexWave", {"Vector": co, "Scale": scale * .8, "Distortion": 1.2, "Detail": 2., "Detail Scale": 3.}, bands_direction="Z")
        n1 = s.n("TexNoise", {"Vector": co, "Scale": 9., "Detail": 8., "Roughness": .65}); fz = s.n("TexNoise", {"Vector": co, "Scale": 700., "Detail": 3.})
        h = s.math("ADD", s.math("MULTIPLY", w1.outputs["Fac"], w2.outputs["Fac"]), s.math("MULTIPLY", fz, .6))
        c = s.mix(s.ramp(n1, [(.3, 0.), (.75, 1.)]), col, col2)
        s.p(Base_Color=c, Roughness=rough, Sheen_Weight=sheen, Sheen_Roughness=.45, Specular_IOR_Level=.2, Normal=s.bump(h, .35, .0008, s.bump(n1, .10, .006)))
        return s, c, co
    s, c, co = fabric("tee", (.62, .605, .57), (.55, .535, .50), 260., .25); M["tee"] = s.m
    s, c, co = fabric("pants", (.016, .018, .024), (.024, .026, .033), 200., .5)
    st = s.n("Attribute", attribute_name="stripe").outputs["Fac"]         # metres from the outer side seam
    band = lambda a, b: s.math("MULTIPLY", s.math("GREATER_THAN", st, a), s.math("LESS_THAN", st, b))
    s.p(Base_Color=s.mix(s.math("LESS_THAN", st, .013), c, (.60, .60, .58))); M["pants"] = s.m
    # ---- hair
    m = bpy.data.materials.new("hair"); m.use_nodes = True; nt = m.node_tree; nt.nodes.remove(nt.nodes["Principled BSDF"])
    h = nt.nodes.new("ShaderNodeBsdfHairPrincipled"); h.parametrization = "MELANIN"; h.inputs["Melanin"].default_value = 1.; h.inputs["Melanin Redness"].default_value = .15
    h.inputs["Roughness"].default_value = .32; h.inputs["Random Color"].default_value = .25
    nt.links.new(h.outputs[0], nt.nodes["Material Output"].inputs[0]); M["hair"] = m
    # ---- polished concrete floor
    s = Mat("concrete"); g = s.n("NewGeometry").outputs["Position"]
    big = s.n("TexNoise", {"Vector": g, "Scale": .55, "Detail": 9., "Roughness": .62, "Distortion": .5}); mid = s.n("TexNoise", {"Vector": g, "Scale": 3.2, "Detail": 10., "Roughness": .7})
    fine = s.n("TexNoise", {"Vector": g, "Scale": 60., "Detail": 6., "Roughness": .7}); agg = s.n("TexVoronoi", {"Vector": g, "Scale": 140.})
    c = s.mix(s.ramp(big, [(.32, 0.), (.68, 1.)]), (.135, .128, .118), (.25, .238, .22)); c = s.mix(s.ramp(mid, [(.38, .65), (.62, 0.)]), c, (.10, .094, .088))
    c = s.mix(s.math("MULTIPLY", s.ramp(agg.outputs["Color"], [(.55, 0.), (.9, 1.)]), .22), c, (.34, .33, .31))
    # hairline cracks
    wob = s.n("VectorMath", {0: g, 1: s.n("VectorMath", {0: s.n("TexNoise", {"Vector": g, "Scale": 2.5, "Detail": 8.}).outputs["Color"], 1: (.45, .45, 0)}, operation="MULTIPLY")}, operation="ADD")
    cr = s.n("TexVoronoi", {"Vector": wob, "Scale": .28}, feature="DISTANCE_TO_EDGE"); crack = s.ramp(cr, [(.0, 1.), (.0016, 0.)])
    sep = s.n("SeparateXYZ", {0: g})
    def joint(ax, off): return s.math("LESS_THAN", s.math("ABSOLUTE", s.math("SUBTRACT", s.math("PINGPONG", s.math("ADD", sep.outputs[ax], off), 1.75), 0.)), .004)
    jt = s.math("MAXIMUM", joint("X", 1.1), joint("Y", 1.0)); lines = s.math("MAXIMUM", s.math("MULTIPLY", crack, .75), jt)
    c = s.mix(lines, c, (.025, .023, .021))
    # shoe scuffs
    scv = s.n("Mapping", {"Vector": g, "Scale": (1.2, 9., 1.), "Rotation": (0, 0, .6)}); sc = s.n("TexNoise", {"Vector": scv, "Scale": 2.2, "Detail": 9., "Roughness": .72}); scuff = s.ramp(sc, [(.63, 0.), (.72, .5)])
    c = s.mix(scuff, c, (.06, .056, .052))
    r = s.mix(s.ramp(mid, [(.3, 0.), (.7, 1.)]), (.20, .20, .20), (.42, .42, .42)); r = s.mix(scuff, r, (.6, .6, .6))
    s.p(Base_Color=c, Roughness=r, Specular_IOR_Level=.5, Normal=s.bump(s.math("SUBTRACT", s.math("MULTIPLY", fine, .12), lines), .35, .003, s.bump(big, .12, .02))); M["floor"] = s.m
    # ---- brick
    s = Mat("brick"); g = s.n("TexCoord").outputs["UV"]
    dv = s.n("VectorMath", {0: g, 1: s.n("VectorMath", {0: s.n("TexNoise", {"Vector": g, "Scale": 7., "Detail": 5.}).outputs["Color"], 1: (.012, .012, 0)}, operation="MULTIPLY")}, operation="ADD")
    b = s.n("TexBrick", {"Vector": dv, "Color1": (.23, .075, .045, 1), "Color2": (.36, .155, .095, 1), "Mortar": (.30, .275, .245, 1), "Scale": 1., "Mortar Size": .007, "Mortar Smooth": .35, "Bias": -.1, "Brick Width": .225, "Row Height": .075})
    n1 = s.n("TexNoise", {"Vector": g, "Scale": 1.1, "Detail": 10., "Roughness": .7}); n2 = s.n("TexNoise", {"Vector": g, "Scale": 38., "Detail": 8., "Roughness": .7})
    c = s.mix(s.ramp(n1, [(.42, 0.), (.66, .6)]), b.outputs["Color"], (.40, .36, .32)); c = s.mix(s.ramp(n2, [(.35, .55), (.6, 0.)]), c, (.09, .045, .034))
    ht = s.math("ADD", s.math("MULTIPLY", b.outputs["Fac"], -1.), s.math("MULTIPLY", n2, .5))
    s.p(Base_Color=c, Roughness=.88, Specular_IOR_Level=.25, Normal=s.bump(ht, .9, .012)); M["brick"] = s.m
    # ---- misc
    s = Mat("steel"); n = s.n("TexNoise", {"Scale": 25., "Detail": 6.}); s.p(Base_Color=(.022, .024, .026, 1), Roughness=s.ramp(n, [(.3, .35), (.7, .65)]), Metallic=.3); M["steel"] = s.m
    s = Mat("plaster"); g = s.n("NewGeometry").outputs["Position"]; n = s.n("TexNoise", {"Vector": g, "Scale": 1.4, "Detail": 10., "Roughness": .68}); s.p(Base_Color=s.mix(n, (.40, .385, .36), (.56, .545, .52)), Roughness=.9, Normal=s.bump(n, .3, .02)); M["plaster"] = s.m
    s = Mat("wood"); g = s.n("TexCoord").outputs["Object"]; mp = s.n("Mapping", {"Vector": g, "Scale": (1.5, 14., 14.)}); n = s.n("TexNoise", {"Vector": mp, "Scale": 2.2, "Detail": 9., "Roughness": .6, "Distortion": .8})
    s.p(Base_Color=s.ramp(n, [(.3, (.10, .052, .024)), (.7, (.30, .17, .085))]), Roughness=.55, Normal=s.bump(n, .2, .003)); M["wood"] = s.m
    s = Mat("grille"); g = s.n("TexCoord").outputs["Object"]; v = s.n("TexVoronoi", {"Vector": g, "Scale": 90.}); s.p(Base_Color=(.012, .012, .013, 1), Roughness=.6, Normal=s.bump(v.outputs["Distance"], .8, .004)); M["grille"] = s.m
    s = Mat("sky"); s.nt.nodes.remove(s.b); e = s.nt.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = (.80, .90, 1., 1); e.inputs[1].default_value = 5.5; s.nt.links.new(e.outputs[0], s.out.inputs[0]); M["sky"] = s.m
    return M


def baked(name, rough, bump_strength, bump_dist, spec):
    s = Mat(name + "_baked"); uv = s.n("UVMap").outputs[0]; d = f"{ROOT}/tex/{name}"
    s.p(Base_Color=s.img(d + "_color.png", uv=uv), Roughness=s.img(d + "_rough.png", "Non-Color", uv), Specular_IOR_Level=spec,
        Normal=s.n("NormalMap", {"Color": s.img(d + "_normal.png", "Non-Color", uv), "Strength": 1.}))
    return s.m


def bake_textures(res=(8192, 8192)):
    """evaluate the procedural floor / back wall once; path tracing then only needs image lookups"""
    os.makedirs(f"{ROOT}/tex", exist_ok=True); s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.samples = 2; s.cycles.use_denoising = False
    for n in ("floor", "back"):
        o = bpy.data.objects[n]; m = o.data.materials[0]; nt = m.node_tree; me = o.data; w, h = o.dimensions.x, max(o.dimensions.y, o.dimensions.z)
        l = me.uv_layers.get("bake") or me.uv_layers.new(name="bake"); co = np.array([me.vertices[x.vertex_index].co[:] for x in me.loops]); q = co[:, [0, 1]] if n == "floor" else co[:, [0, 2]]
        q = (q - q.min(0)) / np.ptp(q, axis=0); l.data.foreach_set("uv", q.astype("f4").ravel()); l.active = True
        s.render.bake.margin = 0; bpy.context.view_layer.objects.active = o; o.select_set(True)
        for typ, suf in (("DIFFUSE", "color"), ("ROUGHNESS", "rough"), ("NORMAL", "normal")):
            im = bpy.data.images.new(n + suf, 4096, int(4096 * h / w) // 2 * 2, alpha=False); im.colorspace_settings.name = "sRGB" if suf == "color" else "Non-Color"
            t = nt.nodes.new("ShaderNodeTexImage"); t.image = im; nt.nodes.active = t
            bpy.ops.object.bake(type=typ, pass_filter={"COLOR"} if typ == "DIFFUSE" else set(), use_clear=True, target="IMAGE_TEXTURES")
            im.filepath_raw = f"{ROOT}/tex/{n}_{suf}.png"; im.file_format = "PNG"; im.save(); nt.nodes.remove(t); print("baked", n, suf, flush=True)
        o.select_set(False)


# ------------------------------------------------------------------ environment
def box(name, c, sz, mat, bevel=.0, rot=0.):
    c, h = np.array(c, float), np.array(sz, float) / 2
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
    o = mesh(name, v, [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]], mat=mat, smooth=False); o.location = c; o.rotation_euler[2] = rot
    if bevel: b = o.modifiers.new("b", "BEVEL"); b.width = bevel; b.segments = 3
    return o


def cyl(name, a, b, r, mat, n=24):
    a, b = Vector(a), Vector(b); d = b - a; q = d.to_track_quat("Z", "Y"); th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = [tuple(a + q @ Vector((r * math.cos(t), r * math.sin(t), z))) for z in (0, d.length) for t in th]
    f = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    me = bpy.data.meshes.new(name); me.from_pydata(v, [], f + [list(range(n))[::-1], list(range(n, 2 * n))]); me.shade_smooth(); me.materials.append(mat)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return o


def wall(name, p0, ux, w, h, mat, holes=()):
    """wall in the plane (ux, z) with rectangular holes (u0,u1,z0,z1); uv in metres"""
    us = sorted({0, w, *[x for a in holes for x in a[:2]]}); zs = sorted({0, h, *[x for a in holes for x in a[2:]]}); V, F, UVs = [], [], []
    p0, ux = np.array(p0, float), np.array(ux, float)
    for i in range(len(us) - 1):
        for j in range(len(zs) - 1):
            cu, cz = (us[i] + us[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
            if any(a[0] < cu < a[1] and a[2] < cz < a[3] for a in holes): continue
            k = len(V)
            for u, z in ((us[i], zs[j]), (us[i + 1], zs[j]), (us[i + 1], zs[j + 1]), (us[i], zs[j + 1])): V.append(p0 + ux * u + [0, 0, z]); UVs.append((u, z))
            F.append([k, k + 1, k + 2, k + 3])
    return mesh(name, V, F, np.array(UVs), F, mat, smooth=False)


def environment(M):
    B = os.path.exists(f"{ROOT}/tex/back_normal.png") and not os.environ.get("NOBAKE")
    fl, bk = (baked("floor", 0, 0, 0, .5), baked("back", 0, 0, 0, .25)) if B else (M["floor"], M["brick"])
    X0, X1, Y0, Y1, HH = -6.2, 7.0, -8.5, 5.2, 4.6
    mesh("floor", [(X0, Y0, 0), (X1, Y0, 0), (X1, Y1, 0), (X0, Y1, 0)], [[0, 1, 2, 3]], np.array([(0, 0), (1, 0), (1, 1), (0, 1.)]), [[0, 1, 2, 3]], mat=fl, smooth=False)
    mesh("ceiling", [(X0, Y0, HH), (X1, Y0, HH), (X1, Y1, HH), (X0, Y1, HH)], [[0, 3, 2, 1]], mat=M["plaster"], smooth=False)
    bw = wall("back", (X0, Y1, 0), (1, 0, 0), X1 - X0, HH, bk)
    if B: bw.data.uv_layers[0].data.foreach_set("uv", (np.array([(0, 0), (1, 0), (1, 1), (0, 1.)], "f4")).ravel())
    wall("right", (X1, Y0, 0), (0, 1, 0), Y1 - Y0, HH, M["brick"]); wall("front", (X0, Y0, 0), (1, 0, 0), X1 - X0, HH, M["plaster"])
    # window wall on the left
    wins = [(u, u + 2.5, .95, 3.95) for u in (.9, 4.15, 7.4, 10.65)]
    wall("left", (X0, Y0, 0), (0, 1, 0), Y1 - Y0, HH, M["brick"], wins); wall("left_out", (X0 - .32, Y0, 0), (0, 1, 0), Y1 - Y0, HH, M["brick"], wins)
    for u0, u1, z0, z1 in wins:
        y0, y1 = Y0 + u0, Y0 + u1; xm = X0 - .2
        for c, sz in ((( X0 - .16, (y0 + y1) / 2, z0 - .02), (.42, u1 - u0 + .08, .05)), ((X0 - .16, (y0 + y1) / 2, z1 + .01), (.32, u1 - u0, .03)), ((X0 - .16, y0 - .01, (z0 + z1) / 2), (.32, .03, z1 - z0)), ((X0 - .16, y1 + .01, (z0 + z1) / 2), (.32, .03, z1 - z0))): box("reveal", c, sz, M["plaster"])
        for y in np.linspace(y0, y1, 5): box("mull", (xm, y, (z0 + z1) / 2), (.045, .035, z1 - z0), M["steel"])
        for z in np.linspace(z0, z1, 6): box("mull", (xm, (y0 + y1) / 2, z), (.045, y1 - y0, .035), M["steel"])
        l = bpy.data.lights.new("win", "AREA"); l.shape = "RECTANGLE"; l.size, l.size_y = z1 - z0, y1 - y0; l.energy = 170; l.color = (.84, .92, 1.)
        o = bpy.data.objects.new("win", l); bpy.context.scene.collection.objects.link(o); o.location = (X0 + .02, (y0 + y1) / 2, (z0 + z1) / 2); o.rotation_euler = (0, -math.pi / 2, 0); o.visible_camera = False; o.visible_glossy = False
    mesh("sky", [(X0 - 2.5, Y0 - 6, -2), (X0 - 2.5, Y1 + 6, -2), (X0 - 2.5, Y1 + 6, 9), (X0 - 2.5, Y0 - 6, 9)], [[0, 1, 2, 3]], mat=M["sky"], smooth=False).visible_shadow = False
    # structure
    for y in np.arange(Y0 + 1.2, Y1, 2.6):
        box("beam_w", ((X0 + X1) / 2, y, HH - .19), (X1 - X0, .02, .30), M["steel"]); box("beam_f", ((X0 + X1) / 2, y, HH - .34), (X1 - X0, .18, .02), M["steel"])
    for x in (-2.9, 3.9):
        cyl("col", (x, 3.9, 0), (x, 3.9, HH), .11, M["steel"], 32); box("base", (x, 3.9, .012), (.42, .42, .024), M["steel"], .004)
    cyl("pipe", (X0, Y1 - .16, 3.75), (X1, Y1 - .16, 3.75), .055, M["steel"]); cyl("pipe2", (X0, Y1 - .13, 3.55), (X1, Y1 - .13, 3.55), .03, M["steel"])
    box("skirt", ((X0 + X1) / 2, Y1 - .015, .07), (X1 - X0, .03, .14), M["steel"], .004)
    # speaker stack, bench, crates
    for k, z in enumerate((.36, 1.05)):
        box("spk", (2.55, 4.55, z), (.62, .55, .68), M["steel"], .015, .08 - .05 * k); box("gr", (2.55 + (.02 if k == 0 else .008), 4.27, z), (.56, .015, .62), M["grille"], .004, .08 - .05 * k)
        for zz, r in ((-.10, .21), (.2, .07)): o = cyl("cone", (2.56, 4.262, z + zz), (2.56, 4.255, z + zz), r, M["grille"], 48)
    box("bench", (-.6, 4.7, .45), (2.2, .36, .05), M["wood"], .006)
    for x in (-1.5, .3): box("leg", (x, 4.7, .21), (.05, .32, .42), M["steel"], .003)
    box("crate", (4.9, 4.45, .25), (.6, .5, .5), M["wood"], .008, .3); box("crate2", (5.55, 4.6, .2), (.45, .45, .4), M["wood"], .008, -.2)
    # hanging lamps (practicals, warm)
    for x in (-.8, 2.6):
        cyl("cord", (x, 3.2, 3.05), (x, 3.2, HH), .006, M["steel"], 8)
        n = 40; th = np.linspace(0, 2 * np.pi, n, endpoint=False); prof = [(.03, .20), (.05, .17), (.12, .12), (.19, .04), (.20, 0.)]
        V = [(x + r * math.cos(t), 3.2 + r * math.sin(t), 2.85 + z) for r, z in prof for t in th]; F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(len(prof) - 1) for j in range(n)]
        mesh("shade", V, F, mat=M["steel"]).modifiers.new("s", "SOLIDIFY").thickness = .004
        l = bpy.data.lights.new("bulb", "POINT"); l.energy = 28; l.color = (1., .66, .36); l.shadow_soft_size = .045; o = bpy.data.objects.new("bulb", l); bpy.context.scene.collection.objects.link(o); o.location = (x, 3.2, 2.88)
    # sun through the windows + soft bounce card from camera right
    l = bpy.data.lights.new("sun", "SUN"); l.energy = 5.5; l.angle = math.radians(.6); l.color = (1., .86, .68); o = bpy.data.objects.new("sun", l); bpy.context.scene.collection.objects.link(o)
    o.rotation_euler = Vector((.80, .12, -.46)).to_track_quat("-Z", "Y").to_euler()
    l = bpy.data.lights.new("key", "AREA"); l.shape = "DISK"; l.size = 2.2; l.energy = 130; l.color = (1., .95, .88); o = bpy.data.objects.new("key", l); bpy.context.scene.collection.objects.link(o)
    o.location = (3.6, -4.8, 3.6); o.rotation_euler = (Vector((0, 0, .8)) - o.location).to_track_quat("-Z", "Y").to_euler(); o.visible_camera = False; o.visible_glossy = False
    w = bpy.data.worlds.new("w"); bpy.context.scene.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.5, .6, .75, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .12


# ------------------------------------------------------------------ character
def hair(M, meta, key_rate):
    """short cropped hair as ~45k real strands, rigidly carried by the head"""
    V, F = C["body_v"], C["body_f"]; tree = cKDTree(C["hair_v"]); d = tree.query(V)[0]
    fn = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]); vn = np.zeros_like(V)
    for k in range(4): np.add.at(vn, F[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9
    top = V[:, 2].max(); hz = top - .115
    # hairline: forehead line sweeps down in front of the ears, neckline at the back
    y = V[:, 1] - V[V[:, 2] > hz][:, 1].mean(); line = np.interp(y, [-.095, -.07, -.03, .02, .06, .10], [.060, .068, .110, .138, .165, .180])
    ears = (np.abs(V[:, 0]) > .070) & (V[:, 2] < top - .10) & (np.abs(y - .0) < .035)
    ok = (d < .020) & (V[:, 2] > top - line) & ~ears; fok = ok[F].all(1); area = np.linalg.norm(fn, axis=1) / 2; p = np.where(fok, area, 0); p /= p.sum()
    n = 80000; k = rng.choice(len(F), n, p=p); u = rng.random((n, 2)); a, b = u[:, :1], u[:, 1:]
    q = V[F[k]]; P = (1 - a) * (1 - b) * q[:, 0] + a * (1 - b) * q[:, 1] + a * b * q[:, 2] + (1 - a) * b * q[:, 3]
    q = vn[F[k]]; Nn = (1 - a) * (1 - b) * q[:, 0] + a * (1 - b) * q[:, 1] + a * b * q[:, 2] + (1 - a) * b * q[:, 3]; Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    yp = P[:, 1] - V[V[:, 2] > hz][:, 1].mean(); edge = top - np.interp(yp, [-.095, -.07, -.03, .01, .045, .07, .10], [.054, .060, .082, .100, .125, .160, .172]) + np.abs(rng.normal(size=n)) * .004
    ear = (np.abs(P[:, 0]) > .066) & (P[:, 2] < top - .088) & (np.abs(yp) < .045); kp = (P[:, 2] > edge) & ~ear; P, Nn = P[kp], Nn[kp]; n = len(P)
    h = (P[:, 2] - (top - .14)) / .14; L = .006 + .020 * np.clip((h - .25) / .5, 0, 1) ** 1.2; L *= rng.uniform(.75, 1.1, n)        # faded sides, longer top
    comb = np.array([0, -.55, .1]) + rng.normal(size=(n, 3)) * .28; comb -= Nn * (comb * Nn).sum(1, keepdims=True); S = 6; pts = np.zeros((n, S, 3)); pts[:, 0] = P - Nn * .001
    for i in range(1, S):
        w = i / (S - 1); dr = Nn * (1 - .45 * w) + comb * (.45 + .75 * w); dr /= np.linalg.norm(dr, axis=1, keepdims=True); pts[:, i] = pts[:, i - 1] + dr * (L / (S - 1))[:, None]
    hc = bpy.data.hair_curves.new("hair"); hc.add_curves([S] * n); hc.position_data.foreach_set("vector", pts.astype("f4").ravel())
    r = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT"); r.data.foreach_set("value", np.tile(np.linspace(.00009, .00004, S), n).astype("f4"))
    hc.materials.append(M["hair"]); o = bpy.data.objects.new("hair", hc); bpy.context.scene.collection.objects.link(o); o.rotation_mode = "QUATERNION"
    H = meta["head"][int(meta["pre"]):]; prev = None; loc, quat = [], []
    for h34 in H:
        mt = Matrix([*map(list, h34), [0, 0, 0, 1]]); qn = mt.to_quaternion()
        if prev is not None and qn.dot(prev) < 0: qn.negate()
        prev = qn; loc.append(mt.translation[:]); quat.append(qn[:])
    keyed(o, "location", np.array(loc), key_rate); keyed(o, "rotation_quaternion", np.array(quat), key_rate)


def keyed(o, path, arr, rate, first=1.):
    """dense linear f-curves; arr sampled at 60 Hz, `rate` samples per frame"""
    for t, val in enumerate(arr):
        setattr(o, path, val); o.keyframe_insert(path, frame=first + t / rate)


def character(M, rate, pre):
    st = rate - pre                      # MESH_CACHE evaluates sample = frame * scale - start
    def add(k, v, f, uv=None, fuv=None, sub=1, hide=None, w=None):
        f = np.asarray(f)
        if hide is not None:
            m = np.zeros(len(v), bool); m[hide[hide < len(v)]] = True; ok = ~m[f].all(1); f = f[ok]; fuv = fuv[ok]
        o = mesh(k, v, f, uv, fuv, M[k]); cached(o, f"{ROOT}/cache/{k}.pc2", st, rate); return o
    under = C["suit_del"]; under = under[under < len(C["body_v"])]; uz = C["body_v"][under, 2]
    hide = np.unique(np.concatenate([under[(uz < 1.12) & (uz > .05)], C["shoes_del"]]))          # never visible: below the waistband, inside the shoes
    o = add("body", C["body_v"], C["body_f"], C["body_uv"], C["body_fuv"], hide=hide)
    g = o.vertex_groups.new(name="under"); g.add([int(i) for i in under[uz >= 1.12]], 1., "REPLACE")
    dm = o.modifiers.new("under", "DISPLACE"); dm.vertex_group = "under"; dm.strength = -.004; dm.mid_level = 0       # keeps skin beneath the shirt
    o.modifiers.new("s", "SUBSURF").render_levels = 1
    for k in ("eyes", "brows", "lashes", "teeth", "shoes"):
        o = add(k, C[k + "_v"], C[k + "_f"], C[k + "_uv"], C[k + "_fuv"])
        if k == "shoes": o.modifiers.new("s", "SUBSURF").render_levels = 1
    for k in ("tee", "pants"):
        z = np.load(f"{ROOT}/cache/{k}_mesh.npz"); o = mesh(k, z["v"], z["f"], mat=M[k]); cached(o, f"{ROOT}/cache/{k}.pc2", st, rate)
        a = o.data.attributes.new("rest", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", z["v"].astype("f4").ravel())
        if k == "pants":
            v = z["v"]; sd = np.sign(v[:, 0]); zz = v[:, 2]; hipx = np.interp(zz, [.07, .5, .9, 1.05], [.198, .15, .10, .0]); cy = np.interp(zz, [.07, .5, .9, 1.05], [-.015, -.03, -.01, -.02])
            ang = np.arctan2(v[:, 1] - cy, sd * v[:, 0] - hipx); r = np.hypot(v[:, 1] - cy, sd * v[:, 0] - hipx); s_ = np.abs(ang) * r
            a = o.data.attributes.new("stripe", "FLOAT", "POINT"); a.data.foreach_set("value", s_.astype("f4"))
        sm = o.modifiers.new("smooth", "SMOOTH"); sm.factor = .5; sm.iterations = 2
        so = o.modifiers.new("solid", "SOLIDIFY"); so.thickness = .0016; so.offset = 0
        su = o.modifiers.new("sub", "SUBSURF"); su.render_levels = 1; su.levels = 0
    for o in bpy.data.objects:
        for md in o.modifiers:
            if md.type == "SUBSURF": md.levels = 0


def camera(name, com, n, fps):
    """main: slow arc with a hand-held feel, tracking the centre of mass"""
    s = bpy.context.scene; c = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); s.collection.objects.link(c); s.camera = c; c.rotation_mode = "QUATERNION"
    c.data.sensor_width = 36; c.data.lens = 34 if name == "main" else 45; c.data.dof.use_dof = True; c.data.dof.aperture_fstop = 2.4 if name == "main" else 2.8
    k = np.hanning(75); k /= k.sum(); tgt = np.stack([np.convolve(np.pad(com[:, i], 37, "edge"), k, "valid") for i in range(3)], 1)      # 60 Hz smoothed
    t = np.arange(len(com)) / 60; u = t / t[-1]; e = u * u * (3 - 2 * u)
    if name == "main": az = np.radians(-68 - 34 * e); dist = 4.75 - .2 * np.sin(np.pi * u); zc = .78 + .12 * np.sin(np.pi * u); look = np.array([0, 0, 1.0])
    else: az = np.radians(-118 + 30 * u); dist = 3.7 + 0 * u; zc = .42 + 0 * u; look = np.array([0, 0, .86])
    sh = lambda f, p: np.sin(2 * np.pi * f * t + p) * .6 + np.sin(2 * np.pi * f * 2.3 * t + 1.7 * p) * .3 + np.sin(2 * np.pi * f * 4.1 * t + p * p) * .12
    T = tgt * [1, 1, 0] + look; T += np.stack([sh(.31, 1.), sh(.27, 2.), sh(.36, 3.)], 1) * .014
    P = T * [.55, .55, 0] + np.stack([np.cos(az) * dist, np.sin(az) * dist, zc], 1) + np.stack([sh(.22, 4.), sh(.25, 5.), sh(.33, 6.)], 1) * .012
    prev = None; Q = []
    for a, b in zip(P, T):
        q = (Vector(b) - Vector(a)).to_track_quat("-Z", "Y")
        if prev is not None and q.dot(prev) < 0: q.negate()
        prev = q; Q.append(q[:])
    r = 60 / fps; keyed(c, "location", P, r); keyed(c, "rotation_quaternion", np.array(Q), r)
    fd = np.linalg.norm(com - P, axis=1)
    for i in range(0, len(fd), 3): c.data.dof.focus_distance = fd[i]; c.data.dof.keyframe_insert("focus_distance", frame=1 + i / r)
    for idb in (c, c.data):
        pass


def build(cam="main", fps=FPS, res=(1280, 720), spp=96):
    bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene
    pf = bpy.context.preferences.edit; pf.keyframe_new_interpolation_type = "LINEAR"
    meta = np.load(f"{ROOT}/cache/meta.npz"); pre = int(meta["pre"]); n = int(meta["n"]) - pre; rate = 60 / fps
    M = materials(); environment(M); character(M, rate, pre); hair(M, meta, rate)
    camera(cam, np.load(f"{ROOT}/cache/com.npy"), n, fps)
    s.frame_start, s.frame_end = 1, int((n - 1) / rate) + 1
    r = s.render; r.engine = "CYCLES"; r.fps = int(fps) if fps >= 1 else 30; r.resolution_x, r.resolution_y = res; r.use_motion_blur = True; r.motion_blur_shutter = .38; r.use_persistent_data = True
    cy = s.cycles; cy.device = "CPU"; cy.samples = spp; cy.use_adaptive_sampling = True; cy.adaptive_threshold = .05; cy.adaptive_min_samples = 12; cy.use_denoising = True; cy.denoiser = "OPENIMAGEDENOISE"; cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    cy.max_bounces = 4; cy.diffuse_bounces = 3; cy.glossy_bounces = 2; cy.transmission_bounces = 4; cy.transparent_max_bounces = 12; cy.sample_clamp_indirect = 4.; cy.blur_glossy = 1.; cy.caustics_reflective = cy.caustics_refractive = False
    cy.use_light_tree = False
    s.view_settings.view_transform = "AgX"; s.view_settings.look = "AgX - Medium High Contrast"; s.view_settings.exposure = .25
    r.image_settings.file_format = "PNG"
    return s


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if "=" not in x]; kw = dict(x.split("=") for x in sys.argv[1:] if "=" in x)
    out, first, last, step = a[0], int(a[1]), int(a[2]), int(a[3]); w, h, spp = (int(x) for x in a[4:7]) if len(a) > 4 else (1280, 720, 96)
    s = build(kw.get("cam", "main"), float(kw.get("fps", FPS)), (w, h), spp); os.makedirs(out, exist_ok=True)
    if "bake" in kw: bake_textures(); sys.exit()
    if kw.get("save"): bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(kw["save"]))
    for f in range(first, min(last, s.frame_end) + 1, step):
        p = os.path.abspath(f"{out}/{f:04d}.png")
        if os.path.exists(p): continue
        t0 = time.time(); s.frame_set(f); s.render.filepath = p + ".tmp.png"; bpy.ops.render.render(write_still=True); os.replace(p + ".tmp.png", p); print(f"frame {f} {time.time() - t0:.1f}s", flush=True)
