"""Dung 5 chi tiet in 3D cua bo lien ket servo - origami, xuat STL va anh lap rap.
Chay: "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe" -b -P lien_ket_blender.py
Toa do (mm): z = 0 la mat giua tam origami, tam huong len vo, ngon gap xuong z < 0.
x: truc doc tam giua (huong ngon tay), y: huong dai D-E (cap), truc tang song song x.
"""
import bpy, bmesh, math, json, os, struct
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "LienKet")
os.makedirs(OUT, exist_ok=True)
P = json.load(open(os.path.join(HERE, "embrace_gon.json")))["p"]
CAP = json.load(open(os.path.join(OUT, "cap.json")))

# ---------------------------------------------------------------- tham so
GY = P["gy"]; CX = P["gx"] + P["a"]           # tam giua: |x| <= CX, |y| <= GY
T_HALF = 0.8; T_TPU = 0.4                       # tam 2 mm = 0,8 cung + 0,4 TPU + 0,8 cung
ZT0, ZT1 = T_TPU / 2, T_TPU / 2 + T_HALF        # nua tren 0,2..1,0
CI_MAX, CC_MAX = 75.0, 109.0                    # goc gap lon nhat (vat ranh = 1 mm * tan((goc+10)/2))
CI_STOP, CC_STOP = 5.0, 8.0                     # goc cho cua chan mot chieu
CH_CI = math.tan(math.radians((CI_MAX + 10) / 2))
CH_CC = math.tan(math.radians((CC_MAX + 10) / 2))
R_SP, RY, RZ, RR = 10.0, 20.0, 30.0, 4.5        # tang (tam day), con lan
ZD = RZ + RR + R_SP                             # 44,5
XG = 1.75                                       # ranh tang: nhanh +y o x = -XG, nhanh -y o x = +XG
FL0, FL1 = 27.0, 29.5                           # day vo
ZTOP = 59.0; LID = 5.0                          # mat tren vo, nap day 5
HX0, HX1, HY = -24.0, 53.5, 40.5                # vo ngoai
WALL = 2.0
# servo MG996R (do lai servo that truoc khi in)
SV_L, SV_W, SV_H = 40.7, 19.7, 38.5             # dai (y), rong (z), cao vo (x, khong ke truc)
SV_OFF = 10.2                                   # truc lech khoi tam than
SV_TAB_L, SV_TAB_T, SV_TAB_FROM_TOP = 54.0, 2.5, 9.5
SV_HOLE_L, SV_HOLE_W = 49.5, 10.0
SP_X0, SP_X1 = -4.5, 4.5                        # tang
HORN_T, SPLINE_H = 2.5, 4.4
XCASE = SP_X1 + HORN_T + SPLINE_H               # mat tren vo servo ~ 11,4
XTAB = XCASE + SV_TAB_FROM_TOP                  # mat tai servo tua vao vach
SV_YC = SV_OFF
HORN_D, HORN_PCD = 21.0, 14.0                   # dia horn tron (do lai)

# ---------------------------------------------------------------- cong cu hinh hoc
def link(name, bm):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    return ob


def box(x0, x1, y0, y1, z0, z1, name="box"):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector(((x0 + x1) / 2 + v.co.x * (x1 - x0), (y0 + y1) / 2 + v.co.y * (y1 - y0), (z0 + z1) / 2 + v.co.z * (z1 - z0)))
    return link(name, bm)


def cyl(p0, p1, r, seg=64, r2=None, name="cyl"):
    p0, p1 = Vector(p0), Vector(p1); d = p1 - p0
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r if r2 is None else r2, depth=d.length)
    q = Vector((0, 0, 1)).rotation_difference(d.normalized())
    M = Matrix.Translation((p0 + p1) / 2) @ q.to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=M, verts=bm.verts)
    return link(name, bm)


def prism(poly, plane, a0, a1, name="prism"):
    """poly: list (u, v); plane 'xz' -> dun theo y tu a0..a1; 'yz' -> dun theo x."""
    bm = bmesh.new()
    def P3(u, v, a):
        return Vector((u, a, v)) if plane == "xz" else Vector((a, u, v))
    lo = [bm.verts.new(P3(u, v, a0)) for u, v in poly]
    hi = [bm.verts.new(P3(u, v, a1)) for u, v in poly]
    bm.faces.new(lo); bm.faces.new(hi[::-1])
    n = len(poly)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((lo[i], lo[j], hi[j], hi[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return link(name, bm)


def bake(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    old = ob.data; ob.modifiers.clear(); ob.data = me; bpy.data.meshes.remove(old)


def boolean(target, tools, op):
    for t in tools:
        m = target.modifiers.new("b", "BOOLEAN"); m.operation = op; m.object = t; m.solver = "EXACT"
        bake(target)
        bpy.data.objects.remove(t)
    return target


def union(name, parts):
    base = parts[0]; base.name = name
    return boolean(base, parts[1:], "UNION")


def mirror_x(poly_fn, *a):
    return [poly_fn(+1, *a), poly_fn(-1, *a)]


def write_stl(ob, fn):
    me = ob.data; me.calc_loop_triangles()
    with open(fn, "wb") as f:
        f.write(b"origami gripper lien ket".ljust(80, b" "))
        f.write(struct.pack("<I", len(me.loop_triangles)))
        for t in me.loop_triangles:
            f.write(struct.pack("<3f", *t.normal))
            for vi in t.vertices:
                f.write(struct.pack("<3f", *me.vertices[vi].co))
            f.write(b"\0\0")


for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)

# ================================================================ 01 kep tren + gan
cs = math.radians(CC_STOP); tc = math.tan(cs)
def cc_lug(sg):
    pts = [(-1.0, ZT1), (0.0, 1 / math.cos(cs)), (6.0, 1 / math.cos(cs) - 6 * tc), (6.0, 1.8), (3.8, 4.0), (-1.0, 4.0)]
    return prism([(sg * (CX + u), v) for u, v in pts][:: (1 if sg > 0 else -1)], "xz", -3.0, 3.0, "lug")

y0, y1 = GY - (ZT0 * CH_CI), GY - CH_CI         # vat CI mat tren
parts = [prism([(-y0, ZT0), (y0, ZT0), (y1, ZT1), (-y1, ZT1)], "yz", -CX + 0.05, CX - 0.05, "tam"),
         box(-CX + 0.05, CX - 0.05, -3.25, 3.25, ZT1 - 0.01, 4.0),
         box(-25, 25, -2.75, 2.75, 3.9, 15.05),
         prism([(-2.75, 15.0), (2.75, 15.0), (9.0, 19.05), (-9.0, 19.05)], "yz", -25, 25),
         box(-25, 25, -9, 9, 19.0, FL0 - 0.0)] + mirror_x(cc_lug)
k1 = union("01_kep_tren_gan", parts)
holes = [cyl((x, 0, ZT0 - 0.1), (x, 0, 13.0), 0.85, 24) for x in (-18, 0, 18)]          # moi M2 tu ren
holes += [cyl((x, y, FL0 - 7), (x, y, FL0 + 0.1), 2.0, 32) for x in (-17, 17) for y in (-5, 5)]  # lo cay dai oc M3
boolean(k1, holes, "DIFFERENCE")

# ================================================================ 02 kep duoi
ci = math.radians(CI_STOP); ti = math.tan(ci)
x0, x1 = CX - ZT0 * CH_CC, CX - (ZT1) * CH_CC
def ci_lug(sy, xc):
    pts = [(-1.0, -ZT1), (0.0, -1 / math.cos(ci)), (5.0, -1 / math.cos(ci) + 5 * ti), (5.0, -1.8), (3.5, -2.2), (-1.0, -2.2)]
    poly = [(sy * (GY + u), v) for u, v in pts]
    return prism(poly if sy > 0 else poly[::-1], "yz", xc - 3, xc + 3, "lug")

parts = [prism([(-x0, -ZT0), (-x1, -ZT1), (x1, -ZT1), (x0, -ZT0)], "xz", -GY + 0.05, GY - 0.05, "tam"),
         box(-25.5, 25.5, -3.5, 3.5, -2.2, -ZT1 + 0.01)]
parts += [ci_lug(sy, xc) for sy in (1, -1) for xc in (-12, 12)]
k2 = union("02_kep_duoi", parts)
holes = []
for x in (-18, 0, 18):
    holes += [cyl((x, 0, -2.3), (x, 0, -ZT0 + 0.1), 1.1, 24), cyl((x, 0, -2.21), (x, 0, -1.11), 2.1, 32, r2=1.1)]
boolean(k2, holes, "DIFFERENCE")

# ================================================================ 03 vo hop
parts = [box(HX0, HX1, -HY, HY, FL0, ZTOP)]
vo = union("03_vo_hop", parts)
cut = [box(HX0 + WALL, HX1 - WALL, -HY + WALL, HY - WALL, FL1, ZTOP + 1)]
boolean(vo, cut, "DIFFERENCE")
add = []
for sy, xr in ((1, -XG), (-1, XG)):                    # ma kep con lan
    for side in (-1, 1):
        xa, xb = (xr + 3.0, xr + 5.5) if side > 0 else (xr - 5.5, xr - 3.0)
        add.append(box(xa, xb, sy * 14.5 if sy > 0 else -27.0, 27.0 if sy > 0 else -14.5, 25.0, 36.0))
add.append(box(XTAB - 3.0, XTAB, -HY + 1, HY - 1, FL1 - 0.5, ZTOP))      # vach do servo
for x, y in ((-19.5, 36.0), (-19.5, -36.0), (49.0, 36.0), (49.0, -36.0)):
    add.append(cyl((x, y, FL1 - 0.5), (x, y, ZTOP), 3.5, 40))            # tru bat nap
boolean(vo, add, "UNION")
cut = []
for sy, xr in ((1, -XG), (-1, XG)):
    cut.append(box(xr - 3.0, xr + 3.0, 15.0 if sy > 0 else -29.5, 29.5 if sy > 0 else -15.0, FL0 - 3, FL1 + 0.5))   # cua so cap
    cut.append(cyl((xr - 6, sy * RY, RZ), (xr + 6, sy * RY, RZ), 1.65, 32))                                     # truc M3
cut.append(box(XTAB - 3.5, XTAB + 0.5, SV_YC - SV_L / 2 - 0.25, SV_YC + SV_L / 2 + 0.25, ZD - SV_W / 2 - 0.25, ZD + SV_W / 2 + 0.25))
for dy in (-SV_HOLE_L / 2, SV_HOLE_L / 2):
    for dz in (-SV_HOLE_W / 2, SV_HOLE_W / 2):
        cut.append(cyl((XTAB - 4, SV_YC + dy, ZD + dz), (XTAB + 1, SV_YC + dy, ZD + dz), 1.7, 24))
for x, y in ((-19.5, 36.0), (-19.5, -36.0), (49.0, 36.0), (49.0, -36.0)):
    cut.append(cyl((x, y, ZTOP - 6), (x, y, ZTOP + 1), 2.0, 32))         # lo dai oc cay M3
for x in (-17, 17):
    for y in (-5, 5):
        cut.append(cyl((x, y, FL0 - 1), (x, y, FL1 + 1), 1.7, 24))       # vit M3 xuong gan
cut.append(cyl((HX1 - 4, 0, 38.0), (HX1 + 1, 0, 38.0), 4.5, 40))        # lo day servo
cut.append(box(HX0 - 1, HX0 + 3, -8, 8, 33, 41))                         # lo day nguon / tin hieu
boolean(vo, cut, "DIFFERENCE")

# ================================================================ 04 nap + mat bich
nap = box(HX0, HX1, -HY, HY, ZTOP, ZTOP + LID, "04_nap_bich")
cut = []
for x, y in ((-19.5, 36.0), (-19.5, -36.0), (49.0, 36.0), (49.0, -36.0)):
    cut += [cyl((x, y, ZTOP - 1), (x, y, ZTOP + LID + 1), 1.7, 24), cyl((x, y, ZTOP + LID - 3), (x, y, ZTOP + LID + 1), 3.2, 32)]
for k in range(4):                                                        # ISO 9409-1-50-4-M6 va 31,5-4-M5, dau chim tu duoi
    a = math.radians(45 + 90 * k); x, y = 25 * math.cos(a), 25 * math.sin(a)
    cut += [cyl((x, y, ZTOP - 1), (x, y, ZTOP + LID + 1), 3.3, 32), cyl((x, y, ZTOP - 0.01), (x, y, ZTOP + 3.3), 6.3, 40, r2=3.3)]
    a = math.radians(90 * k); x, y = 15.75 * math.cos(a), 15.75 * math.sin(a)
    cut += [cyl((x, y, ZTOP - 1), (x, y, ZTOP + LID + 1), 2.75, 32), cyl((x, y, ZTOP - 0.01), (x, y, ZTOP + 2.8), 5.25, 40, r2=2.75)]
cut.append(cyl((0, 0, ZTOP + LID - 1.0), (0, 0, ZTOP + LID + 1), 6.0, 48))   # lo dinh tam trung tam
boolean(nap, cut, "DIFFERENCE")

# ================================================================ 05 tang cuon
def ax(x, r, a):                                    # diem tren tang: goc a (do) trong mat yz tinh tu +y
    a = math.radians(a); return (x, r * math.cos(a), ZD + r * math.sin(a))
tang = cyl((SP_X0, 0, ZD), (SP_X1, 0, ZD), 13.0, 96, name="05_tang_cuon")
rc = R_SP - 0.25
cut = [boolean(cyl((xg - 1.15, 0, ZD), (xg + 1.15, 0, ZD), 13.5, 96), [cyl((xg - 2, 0, ZD), (xg + 2, 0, ZD), rc, 96)], "DIFFERENCE") for xg in (-XG, XG)]
cut.append(cyl((SP_X0 - 1, 0, ZD), (SP_X1 + 1, 0, ZD), 3.6, 40))                 # lo vit horn
cut.append(cyl((SP_X1 - 0.8, 0, ZD), (SP_X1 + 1, 0, ZD), HORN_D / 2 + 0.2, 96))   # hoc dinh tam horn
for k in range(4):
    a = 45 + 90 * k
    cut += [cyl(ax(SP_X0 - 1, HORN_PCD / 2, a), ax(SP_X1 + 1, HORN_PCD / 2, a), 1.1, 24),
            cyl(ax(SP_X0 - 1, HORN_PCD / 2, a), ax(SP_X0 + 2, HORN_PCD / 2, a), 2.1, 24)]
dep_p = CAP["cho"]["dep_plus"]
for xg, a_in, a_out, a_cl in ((-XG, dep_p + 15, dep_p + 29, dep_p + 59), (XG, 285, 285, 250)):
    cut.append(cyl(ax(xg, rc + 0.6, a_in), ax(SP_X0 - 0.5, 5.5, a_out), 0.75, 16))     # lo luon cap
    cut.append(cyl(ax(SP_X0 - 1, 5.5, a_cl), ax(SP_X0 + 6, 5.5, a_cl), 0.85, 16))      # vit kep M2
boolean(tang, cut, "DIFFERENCE")

PARTS = [k1, k2, vo, nap, tang]
for ob in PARTS:
    write_stl(ob, os.path.join(OUT, ob.name + ".stl"))
    me = ob.data
    bm = bmesh.new(); bm.from_mesh(me); vol = bm.calc_volume(); bm.free()
    print(f"{ob.name}: {len(me.polygons)} mat, the tich {vol/1000:.2f} cm3, khoi luong PLA 100% ~{vol/1000*1.24:.1f} g")

# ================================================================ mo hinh phu tro de ve
def mat(name, rgb, a=1.0):
    m = bpy.data.materials.new(name); m.diffuse_color = (*rgb, a); return m

def hexc(h):
    h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))

M = dict(k1=mat("k1", hexc("#2a78d6")), k2=mat("k2", hexc("#1b5fae")), vo=mat("vo", hexc("#b8c4cc")), nap=mat("nap", hexc("#8e9ba5")),
         tang=mat("tang", hexc("#eb6834")), servo=mat("servo", hexc("#3a3a3a")), bi=mat("bi", hexc("#d9d9d9")),
         cap=mat("cap", hexc("#1baf7a")), tam=mat("tam", hexc("#f4d9a6")), dot=mat("dot", hexc("#f2b866")), horn=mat("horn", hexc("#f5f5f5")))
for ob, m in zip(PARTS, ("k1", "k2", "vo", "nap", "tang")):
    ob.data.materials.append(M[m])

extra = []
sv = union("servo", [box(XCASE, XCASE + SV_H, SV_YC - SV_L / 2, SV_YC + SV_L / 2, ZD - SV_W / 2, ZD + SV_W / 2),
                     box(XTAB, XTAB + SV_TAB_T, SV_YC - SV_TAB_L / 2, SV_YC + SV_TAB_L / 2, ZD - SV_W / 2, ZD + SV_W / 2),
                     cyl((SP_X1 + HORN_T, 0, ZD), (XCASE + 0.1, 0, ZD), 3.0, 32)])
sv.data.materials.append(M["servo"]); extra.append(sv)
hn = cyl((SP_X1, 0, ZD), (SP_X1 + HORN_T, 0, ZD), HORN_D / 2, 64, name="horn"); hn.data.materials.append(M["horn"]); extra.append(hn)
for sy, xr in ((1, -XG), (-1, XG)):
    b = cyl((xr - 2.5, sy * RY, RZ), (xr + 2.5, sy * RY, RZ), RR, 48, name="bi603"); b.data.materials.append(M["bi"]); extra.append(b)


def load_obj(fn, name):
    V, F, G, g = [], [], [], ""
    for line in open(fn):
        t = line.split()
        if not t:
            continue
        if t[0] == "v":
            V.append(tuple(float(c) for c in t[1:4]))
        elif t[0] == "g":
            g = t[1]
        elif t[0] == "f":
            F.append(tuple(int(c) - 1 for c in t[1:4])); G.append(g)
    me = bpy.data.meshes.new(name); me.from_pydata(V, [], F); me.update()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(M["tam"]); ob.data.materials.append(M["dot"])
    for poly, gg in zip(me.polygons, G):
        poly.material_index = 1 if gg.startswith(("prox", "dist")) else 0
    sol = ob.modifiers.new("day", "SOLIDIFY"); sol.thickness = 2.0; sol.offset = 0.0
    return ob


def cable(pts2d, xc, name):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = 0.45
    sp = cu.splines.new("POLY"); sp.points.add(len(pts2d) - 1)
    for k, (y, z) in enumerate(pts2d):
        sp.points[k].co = (xc, y, z, 1)
    ob = bpy.data.objects.new(name, cu); bpy.context.scene.collection.objects.link(ob); ob.data.materials.append(M["cap"])
    return ob


def arc(c, r, a0, a1, n=16):
    return [(c[0] + r * math.cos(a0 + (a1 - a0) * t / n), c[1] + r * math.sin(a0 + (a1 - a0) * t / n)) for t in range(n + 1)]


def cables(key):
    cp = CAP[key]; obs = []
    pl = cp["plus"]; ang = lambda q, c: math.atan2(q[1] - c[1], q[0] - c[0])
    a0, a1 = ang(pl[1], (RY, RZ)), ang(pl[2], (RY, RZ))
    path = [pl[0]] + arc((RY, RZ), RR, a0, a1) + arc((0, ZD), R_SP, math.radians(CAP["cho"]["dep_plus"]), math.radians(CAP["cho"]["dep_plus"] + 25))
    obs.append(cable(path, -XG, "cap+"))
    mi = cp["minus"]; a0 = ang(mi[1], (-RY, RZ))
    path = [mi[0]] + arc((-RY, RZ), RR, a0, math.pi / 2 if a0 > 0 else math.pi / 2) + arc((0, ZD), R_SP, -math.pi / 2, -math.pi / 2 + math.radians(25))
    obs.append(cable(path, XG, "cap-"))
    return obs


def setup_render(fn, cam_loc, target, ortho=None, res=(1700, 1150)):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"; sc.display.shading.color_type = "MATERIAL"
    sc.display.shading.show_object_outline = True; sc.display.shading.object_outline_color = (0.15, 0.15, 0.15)
    sc.display.shading.show_cavity = True
    if sc.world is None:
        sc.world = bpy.data.worlds.new("w")
    sc.world.color = (1, 1, 1)
    sc.render.resolution_x, sc.render.resolution_y = res; sc.render.film_transparent = False
    sc.view_settings.view_transform = "Standard"
    cam = bpy.data.objects.get("cam")
    if cam is None:
        cd = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam)
    cam.location = Vector(cam_loc)
    d = Vector(target) - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    if ortho:
        cam.data.type = "ORTHO"; cam.data.ortho_scale = ortho
    else:
        cam.data.type = "PERSP"; cam.data.lens = 50
    sc.camera = cam
    sc.render.filepath = fn
    bpy.ops.render.render(write_still=True)


from bpy_extras.object_utils import world_to_camera_view
LAB = {}


def proj(key, pts):
    sc = bpy.context.scene; W, H = sc.render.resolution_x, sc.render.resolution_y
    out = {}
    for k, v in pts.items():
        c = world_to_camera_view(sc, sc.camera, Vector(v)); out[k] = (c.x * W, (1 - c.y) * H)
    LAB[key] = out


# --- anh 1: lap rap, cat theo mat phang cap x = -XG, nhin tu phia -x
tam = load_obj(os.path.join(OUT, "tam_om60.obj"), "tam")
bake(tam)
cb = cables("om60")
XC = -XG
cuts = {}
for ob in (k1, k2, vo, nap, tang, tam):
    c = ob.copy(); c.data = ob.data.copy(); bpy.context.scene.collection.objects.link(c)
    boolean(c, [box(-300, XC, -300, 300, -300, 300)], "DIFFERENCE")
    cuts[ob.name] = c; ob.hide_render = True
extra[2].hide_render = False
Ep = CAP["om60"]["plus"]
setup_render(os.path.join(OUT, "lap_rap_cat.png"), (-300, 0, 18), (0, 0, 18), ortho=150, res=(1700, 1300))
proj("cat", {"01": (XC, -6, 23), "02": (XC, -GY - 2.5, -1.6), "03": (XC, -39.5, 40), "04": (XC, -30, 61.5),
             "05": (XC, -6, 44.5), "servo": (XCASE, -9, 50), "bi": (XC, RY, RZ), "vach": (XTAB, -35, 50), "rib": (XC, 0, 9),
             "cap": (XC, (Ep[0][0] + Ep[1][0]) / 2, (Ep[0][1] + Ep[1][1]) / 2), "E": (0, Ep[0][0], Ep[0][1]),
             "cuon": (XC, 7.6, 51.0), "cuon2": (XC, -6, ZD - R_SP), "san": (XC, 33, 28.2)})
for c in cuts.values():
    c.hide_render = True
for ob in (k1, k2, tang, tam):
    ob.hide_render = False

# --- anh 2: goc nhin ben, khong cat
vo.hide_render = False; nap.hide_render = False
setup_render(os.path.join(OUT, "lap_rap_ngoai.png"), (-170, -190, 120), (8, 0, 5))

# --- anh 3: cac chi tiet in tach roi
for o in list(bpy.context.scene.objects):
    if o.type in ("MESH", "CURVE"):
        o.hide_render = True
lay = {"01_kep_tren_gan": (-115, 0, 8), "02_kep_duoi": (-115, 0, -14), "03_vo_hop": (0, 0, -27), "04_nap_bich": (0, 0, -59 + 52),
       "05_tang_cuon": (100, 0, -44.5 + 10)}
for ob in PARTS:
    c = ob.copy(); c.data = ob.data; bpy.context.scene.collection.objects.link(c)
    c.location = Vector(lay[ob.name]); c.hide_render = False
setup_render(os.path.join(OUT, "chi_tiet.png"), (-10 + 260, -300, 15 + 210), (-10, 0, 12), ortho=290, res=(1900, 1100))
proj("ct", {"01": (-115 + 25, 0, 8 + 23), "02": (-115 + 15, -GY, -14 - 1), "03": (0 + 53.5, 0, 15), "04": (53.5, 0, 52 + 3),
            "05": (100, -13, 10 + 6)})
json.dump(LAB, open(os.path.join(OUT, "nhan.json"), "w"), indent=1)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "lien_ket.blend"))
print("XONG")
