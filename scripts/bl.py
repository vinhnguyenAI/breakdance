"""shared Blender helpers"""
import bpy, numpy as np, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build")
MH = f"{ROOT}/mh_data/"
C = np.load(f"{ROOT}/char.npz", allow_pickle=True)


def mesh(name, v, f, uv=None, fuv=None, mat=None, smooth=True):
    f = np.asarray(f); me = bpy.data.meshes.new(name)
    faces = [list(dict.fromkeys(x)) for x in f.tolist()]
    me.from_pydata(np.asarray(v).tolist(), [], faces)
    if uv is not None:
        l = me.uv_layers.new(name="UV"); co = np.concatenate([uv[np.asarray(fu)[:len(x)]] for fu, x in zip(fuv, faces)]); l.data.foreach_set("uv", co.astype("f4").ravel())
    if smooth: me.shade_smooth()
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    if mat: me.materials.append(mat)
    return o


def cached(o, pc2, start, scale):
    """play a PC2 cache: sample = frame * scale - start"""
    md = o.modifiers.new("cache", "MESH_CACHE"); md.cache_format = "PC2"; md.filepath = os.path.abspath(pc2)
    md.frame_start = start; md.frame_scale = scale; md.interpolation = "LINEAR"; md.time_mode = "FRAME"; md.play_mode = "SCENE"
    return md


def read_pc2(path):
    h = np.fromfile(path, "<i4", 8)      # 12 byte magic + 5 ints
    n, k = int(h[4]), int(h[7]); return np.memmap(path, "<f4", "r", 32, (k, n, 3))
