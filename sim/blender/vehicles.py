"""Procedural emergency / civilian vehicles and a simple street scene for Blender (``bpy``).

Every vehicle is built from primitive geometry (bevelled boxes, cylinders) under
one root empty, so no external assets (and no licences) are needed. Emergency
vehicles carry *lamp units*: small emissive boxes, each with a point light, in
four groups (see ``sim/blender/patterns.py``):

* ``g0`` / ``g1`` - left / right half of the roof light bar (+ rear upper corners),
* ``g2`` / ``g3`` - left / right low lamps (grille, front and rear corners;
  they double as turn indicators).

Every group has its own emission material, so a render can switch one group on
(white, strength 1 x ``LAMP_EMISSION``) and everything else off. Unit objects are
named ``lamp_<group>_<part>_<k>`` (``part`` = ``bar``, ``rear``, ``grille``,
``corner_f``, ``corner_r``); the same names become USD prims in
``sim/blender/export_usd.py``.

Axes: vehicle forward = +X, left = +Y, up = +Z; the origin is on the ground
under the centre of the vehicle.
"""

from __future__ import annotations

import math
import random

import bpy

GROUPS = ("g0", "g1", "g2", "g3")
LAMP_EMISSION = 40.0     # emission strength of a unit in its group pass
LAMP_LIGHT_W = 12.0      # point light power (W) of a unit in its group pass

# vehicle kind -> CARLA-compatible class name of the per-frame JSONL
VEHICLE_CLASS = {"ambulance_van": "karetki", "police_sedan": "policja", "police_van": "policja",
                 "fire_truck": "straz_pozarna", "civilian_sedan": "vehicle", "civilian_suv": "vehicle"}


# ----------------------------------------------------------------------------- materials

def principled(name: str, colour, rough: float = 0.4, metal: float = 0.0, emission=None, strength: float = 0.0,
               checker=None, checker_scale: float = 4.0) -> bpy.types.Material:
    """Principled BSDF material; optional emission and two-colour checker (battenburg) base colour."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
    if checker is not None:
        tex = nt.nodes.new("ShaderNodeTexChecker")
        tex.inputs["Color1"].default_value = (*colour, 1.0)
        tex.inputs["Color2"].default_value = (*checker, 1.0)
        tex.inputs["Scale"].default_value = checker_scale
        coord = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(coord.outputs["Object"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def asphalt(name: str, wet: bool) -> bpy.types.Material:
    """Noise-textured asphalt; ``wet`` lowers the roughness for mirror-like reflections."""
    mat = principled(name, (0.05, 0.05, 0.05), rough=0.12 if wet else 0.85)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 60.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.03, 0.03, 0.03, 1)
    ramp.color_ramp.elements[1].color = (0.11, 0.11, 0.105, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


# ----------------------------------------------------------------------------- primitives

def _link(obj, parent):
    if parent is not None:
        obj.parent = parent
    return obj


def box(name, size, loc, mat, parent=None, bevel=0.04):
    """Axis-aligned bevelled box of ``size`` (x, y, z) centred at ``loc`` (parent space)."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel > 0:
        mod = obj.modifiers.new("bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    obj.data.materials.append(mat)
    return _link(obj, parent)


def wheel(name, radius, width, loc, mat, parent=None):
    """Wheel cylinder with its axis along Y."""
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=width, location=loc, rotation=(math.pi / 2, 0, 0), vertices=20)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    return _link(obj, parent)


class LampRig:
    """Lamp units of one vehicle, grouped for per-group pass rendering."""

    def __init__(self, prefix: str, lens_tint) -> None:
        """Create one emission material per group (initially off)."""
        self.prefix = prefix
        self.units: dict[str, list[bpy.types.Object]] = {g: [] for g in GROUPS}
        self.lights: dict[str, list[bpy.types.Object]] = {g: [] for g in GROUPS}
        self.materials = {g: principled(f"{prefix}_lamp_{g}", lens_tint, rough=0.15, emission=(1, 1, 1), strength=0.0)
                          for g in GROUPS}

    def add(self, group: str, part: str, size, loc, parent, light_dir=None) -> None:
        """Add a unit (emissive box + point light) to ``group``."""
        k = len([u for u in self.units[group] if f"_{part}_" in u.name])
        obj = box(f"lamp_{group}_{part}_{k}", size, loc, self.materials[group], parent, bevel=0.01)
        self.units[group].append(obj)
        ldata = bpy.data.lights.new(f"{self.prefix}_light_{group}_{part}_{k}", "POINT")
        ldata.energy = 0.0
        ldata.shadow_soft_size = 0.05
        ldata.color = (1, 1, 1)
        lobj = bpy.data.objects.new(ldata.name, ldata)
        bpy.context.scene.collection.objects.link(lobj)
        off = light_dir or (0, 0, 0)
        lobj.location = (loc[0] + off[0], loc[1] + off[1], loc[2] + off[2])
        lobj.parent = parent
        self.lights[group].append(lobj)

    def set_group(self, group: str, on: bool) -> None:
        """Switch a whole group to white strength 1 (``on``) or off."""
        self.materials[group].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = LAMP_EMISSION if on else 0.0
        for lobj in self.lights[group]:
            lobj.data.energy = LAMP_LIGHT_W if on else 0.0


# ----------------------------------------------------------------------------- vehicles

LIVERIES = {
    "ambulance_van": [((0.85, 0.85, 0.82), (0.9, 0.75, 0.05)), ((0.9, 0.8, 0.05), (0.05, 0.4, 0.1)),
                      ((0.88, 0.88, 0.86), (0.8, 0.05, 0.05))],
    "police_sedan": [((0.02, 0.05, 0.25), (0.75, 0.75, 0.78)), ((0.75, 0.75, 0.78), (0.05, 0.15, 0.5)),
                     ((0.02, 0.02, 0.02), (0.85, 0.85, 0.85)), ((0.85, 0.85, 0.85), (0.05, 0.1, 0.6))],
    "police_van": [((0.75, 0.75, 0.78), (0.05, 0.15, 0.5)), ((0.02, 0.05, 0.25), (0.85, 0.85, 0.2))],
    "fire_truck": [((0.55, 0.02, 0.02), (0.85, 0.85, 0.85)), ((0.6, 0.05, 0.02), (0.9, 0.8, 0.1))],
}


def build_vehicle(kind: str, rng: random.Random, name: str = "EV", lens_tint=(0.6, 0.65, 0.75)):
    """Build a vehicle under a root empty; return ``(root, LampRig | None, parts)``."""
    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    emergency = kind in LIVERIES
    if emergency:
        body_c, stripe_c = rng.choice(LIVERIES[kind])
    else:
        body_c = rng.choice([(0.6, 0.6, 0.62), (0.05, 0.05, 0.06), (0.4, 0.05, 0.04), (0.1, 0.15, 0.35),
                             (0.85, 0.85, 0.85), (0.25, 0.27, 0.2)])
        stripe_c = None
    paint = principled(f"{name}_paint", body_c, rough=0.3, metal=0.4)
    stripe = principled(f"{name}_stripe", stripe_c, rough=0.35, checker=body_c, checker_scale=rng.choice([3.0, 5.0, 8.0])) if stripe_c else paint
    glass = principled(f"{name}_glass", (0.02, 0.025, 0.03), rough=0.05, metal=0.2)
    rubber = principled(f"{name}_tyre", (0.02, 0.02, 0.02), rough=0.9)
    trim = principled(f"{name}_trim", (0.05, 0.05, 0.05), rough=0.5)
    head = principled(f"{name}_head", (0.8, 0.8, 0.8), rough=0.1, emission=(1.0, 0.95, 0.85), strength=0.0)
    tail = principled(f"{name}_tail", (0.3, 0.02, 0.02), rough=0.2, emission=(1.0, 0.02, 0.01), strength=0.0)
    parts = {"head": head, "tail": tail}
    rig = LampRig(name, lens_tint) if emergency else None

    if kind in ("ambulance_van", "police_van"):
        L, W, H = (5.6, 2.05, 2.5) if kind == "ambulance_van" else (5.2, 2.0, 2.2)
        box(f"{name}_body", (L * 0.72, W, H - 0.35), (-L * 0.14, 0, 0.35 + (H - 0.35) / 2), paint, root, 0.08)
        box(f"{name}_cab", (L * 0.28, W * 0.98, (H - 0.35) * 0.62), (L * 0.36, 0, 0.35 + (H - 0.35) * 0.31), paint, root, 0.1)
        box(f"{name}_windscreen", (0.05, W * 0.85, 0.55), (L * 0.36 + 0.1, 0, 0.35 + (H - 0.35) * 0.55), glass, root, 0.0)
        box(f"{name}_stripe_l", (L * 0.7, 0.01, 0.45), (-L * 0.14, W / 2 + 0.005, 1.05), stripe, root, 0.0)
        box(f"{name}_stripe_r", (L * 0.7, 0.01, 0.45), (-L * 0.14, -W / 2 - 0.005, 1.05), stripe, root, 0.0)
        box(f"{name}_stripe_b", (0.01, W * 0.9, 0.45), (-L / 2 - 0.005, 0, 1.05), stripe, root, 0.0)
        bar_z, bar_x, bar_w = 0.35 + (H - 0.35) * 0.62 + 0.05 + 0.0, L * 0.38, W * 0.9
        roof_top = 0.35 + (H - 0.35)
        bar_z = roof_top + 0.06
        bar_x = L * 0.2
        wr, wx = 0.36, (L * 0.33, -L * 0.3)
        front_x, rear_x, low_z = L / 2, -L / 2, 0.75
    elif kind == "fire_truck":
        L, W, H = 8.5, 2.5, 3.1
        box(f"{name}_body", (L * 0.7, W, H - 0.5), (-L * 0.15, 0, 0.5 + (H - 0.5) / 2), paint, root, 0.06)
        box(f"{name}_cab", (L * 0.28, W * 0.98, (H - 0.5) * 0.9), (L * 0.36, 0, 0.5 + (H - 0.5) * 0.45), paint, root, 0.1)
        box(f"{name}_windscreen", (0.05, W * 0.85, 0.8), (L * 0.5 + 0.02, 0, 0.5 + (H - 0.5) * 0.65), glass, root, 0.0)
        box(f"{name}_stripe_l", (L * 0.95, 0.01, 0.25), (0, W / 2 + 0.005, 1.0), stripe, root, 0.0)
        box(f"{name}_stripe_r", (L * 0.95, 0.01, 0.25), (0, -W / 2 - 0.005, 1.0), stripe, root, 0.0)
        box(f"{name}_ladder", (L * 0.65, 0.8, 0.15), (-L * 0.12, 0, H + 0.1), trim, root, 0.02)
        roof_top = 0.5 + (H - 0.5) * 0.9
        bar_z, bar_x, bar_w = roof_top + 0.06, L * 0.4, W * 0.9
        wr, wx = 0.5, (L * 0.36, -L * 0.3)
        front_x, rear_x, low_z = L / 2, -L / 2, 0.85
    else:  # sedans / suv
        suv = kind == "civilian_suv"
        L, W = (4.7, 1.9) if suv else (4.8, 1.85)
        lower_h = 0.85 if suv else 0.7
        box(f"{name}_body", (L, W, lower_h), (0, 0, 0.3 + lower_h / 2), paint, root, 0.12)
        box(f"{name}_cabin", (L * 0.5, W * 0.88, 0.62), (-L * 0.05, 0, 0.3 + lower_h + 0.31), paint, root, 0.15)
        box(f"{name}_glass_f", (0.04, W * 0.8, 0.45), (L * 0.2 + 0.02, 0, 0.3 + lower_h + 0.3), glass, root, 0.0)
        box(f"{name}_glass_r", (0.04, W * 0.8, 0.42), (-L * 0.3 - 0.02, 0, 0.3 + lower_h + 0.3), glass, root, 0.0)
        box(f"{name}_glass_sl", (L * 0.42, 0.02, 0.42), (-L * 0.05, W * 0.44 + 0.01, 0.3 + lower_h + 0.3), glass, root, 0.0)
        box(f"{name}_glass_sr", (L * 0.42, 0.02, 0.42), (-L * 0.05, -W * 0.44 - 0.01, 0.3 + lower_h + 0.3), glass, root, 0.0)
        if stripe_c:
            box(f"{name}_stripe_l", (L * 0.9, 0.01, 0.3), (0, W / 2 + 0.005, 0.7), stripe, root, 0.0)
            box(f"{name}_stripe_r", (L * 0.9, 0.01, 0.3), (0, -W / 2 - 0.005, 0.7), stripe, root, 0.0)
        roof_top = 0.3 + lower_h + 0.62
        bar_z, bar_x, bar_w = roof_top + 0.05, -L * 0.05, W * 0.8
        wr, wx = 0.33, (L * 0.32, -L * 0.32)
        front_x, rear_x, low_z = L / 2, -L / 2, 0.6

    for i, x in enumerate(wx):
        for side in (1, -1):
            wheel(f"{name}_wheel_{i}_{side}", wr, 0.28, (x, side * (W / 2 - 0.1), wr), rubber, root)
    for side, tag in ((1, "l"), (-1, "r")):
        box(f"{name}_headlight_{tag}", (0.04, 0.35, 0.14), (front_x + 0.01, side * (W / 2 - 0.3), low_z + 0.12), head, root, 0.01)
        box(f"{name}_taillight_{tag}", (0.04, 0.25, 0.18), (rear_x - 0.01, side * (W / 2 - 0.2), low_z + 0.25), tail, root, 0.01)

    if rig is not None:
        box(f"{name}_lightbar", (0.32, bar_w, 0.1), (bar_x, 0, bar_z), trim, root, 0.02)
        n = rng.choice([2, 3, 4])
        uw = bar_w / (2 * n) * 0.85
        for side, g in ((1, "g0"), (-1, "g1")):
            for k in range(n):
                y = side * (bar_w / 2) * (k + 0.5) / n
                rig.add(g, "bar", (0.3, uw, 0.12), (bar_x, y, bar_z + 0.1), root, light_dir=(0.0, 0.0, 0.12))
            if kind in ("ambulance_van", "police_van", "fire_truck"):
                rig.add(g, "rear", (0.06, 0.22, 0.14), (rear_x - 0.02, side * (W / 2 - 0.15), roof_top - 0.12), root,
                        light_dir=(-0.3, 0, 0))
        for side, g in ((1, "g2"), (-1, "g3")):
            rig.add(g, "grille", (0.04, 0.16, 0.07), (front_x + 0.02, side * 0.25, low_z - 0.05), root, light_dir=(0.3, 0, 0))
            rig.add(g, "corner_f", (0.06, 0.08, 0.08), (front_x - 0.05, side * (W / 2 - 0.02), low_z + 0.12), root,
                    light_dir=(0.25, side * 0.15, 0))
            rig.add(g, "corner_r", (0.05, 0.1, 0.1), (rear_x + 0.02, side * (W / 2 - 0.05), low_z + 0.5), root,
                    light_dir=(-0.3, side * 0.1, 0))
    return root, rig, parts


# ----------------------------------------------------------------------------- scene

def build_street(rng: random.Random, wet: bool, night: bool, cross_road: bool):
    """Two-lane road along X with markings, sidewalks, buildings and (at night) street lights.

    Returns ``(ambient_lights, ambient_materials)``: lights and emissive materials
    that belong to the ambient scene and are switched off in the lamp passes.
    """
    ambient_lights, ambient_mats = [], []
    road = asphalt("asphalt", wet)
    walk = principled("sidewalk", (0.35, 0.34, 0.32), rough=0.9 if not wet else 0.3)
    paint = principled("marking", (0.8, 0.8, 0.78), rough=0.6)
    grass = principled("verge", (0.08, 0.13, 0.05), rough=0.95)
    box("road", (600, 8.0, 0.02), (100, 0, -0.01), road, None, 0.0)
    box("ground", (600, 200, 0.01), (100, 0, -0.03), grass, None, 0.0)
    if cross_road:
        box("road_cross", (8.0, 200, 0.021), (0, 0, -0.009), road, None, 0.0)
    for side in (1, -1):
        box(f"sidewalk_{side}", (600, 3.0, 0.15), (100, side * 5.5, 0.06), walk, None, 0.02)
        box(f"edge_line_{side}", (600, 0.12, 0.005), (100, side * 3.75, 0.002), paint, None, 0.0)
    for k in range(-20, 120):
        if cross_road and abs(k * 4.0) < 6:
            continue
        box(f"dash_{k}", (2.0, 0.12, 0.005), (k * 4.0, 0, 0.003), paint, None, 0.0)
    win_e = principled("windows_lit", (0.1, 0.1, 0.1), rough=0.2, emission=(1.0, 0.8, 0.5), strength=1.5 if night else 0.0)
    ambient_mats.append(win_e)
    facade_cols = [(0.55, 0.5, 0.45), (0.7, 0.68, 0.6), (0.4, 0.3, 0.25), (0.6, 0.6, 0.62), (0.75, 0.7, 0.55)]
    for side in (1, -1):
        x = -60.0
        while x < 260:
            w = rng.uniform(8, 22)
            if cross_road and abs(x + w / 2) < w / 2 + 6:
                x += w + 12
                continue
            h = rng.uniform(6, 22)
            d = rng.uniform(8, 14)
            fac = principled(f"facade_{side}_{int(x)}", rng.choice(facade_cols), rough=0.85)
            box(f"bldg_{side}_{int(x)}", (w, d, h), (x + w / 2, side * (8.5 + d / 2), h / 2), fac, None, 0.05)
            if night and rng.random() < 0.7:
                for j in range(int(h // 3.2)):
                    if rng.random() < 0.5:
                        box(f"win_{side}_{int(x)}_{j}", (w * 0.7, 0.02, 1.0), (x + w / 2, side * 8.49, 2.0 + 3.2 * j), win_e, None, 0.0)
            x += w + rng.uniform(0.5, 4)
    if night:
        for k in range(-3, 14):
            for side in (1, -1):
                xs = k * 25.0 + (12.5 if side < 0 else 0)
                pole = principled(f"pole_{k}_{side}", (0.2, 0.2, 0.2), rough=0.5)
                box(f"pole_{k}_{side}", (0.15, 0.15, 7.0), (xs, side * 4.6, 3.5), pole, None, 0.0)
                ld = bpy.data.lights.new(f"street_{k}_{side}", "POINT")
                ld.energy = rng.uniform(600, 1200)
                ld.color = (1.0, 0.75, 0.45)
                ld.shadow_soft_size = 0.3
                lo = bpy.data.objects.new(ld.name, ld)
                lo.location = (xs, side * 3.8, 6.8)
                bpy.context.scene.collection.objects.link(lo)
                ambient_lights.append(lo)
    return ambient_lights, ambient_mats


# ----------------------------------------------------------------------------- imported (photographic) vehicles

def build_gltf_vehicle(path: str, cls_kind: str, length_m: float, yaw_deg: float, rng: random.Random,
                       name: str = "EV", lens_tint=(0.6, 0.65, 0.75)):
    """Import a textured glTF vehicle, scale it to ``length_m`` with its front along +X and add a lamp rig.

    The model's own beacons are left unlit (they are part of the base pass); the rig adds emissive
    units at typical positions derived from the bounding box (roof bar behind the windscreen, upper
    rear corners, grille), so every beacon group still renders as a separate pass.
    Returns ``(root, LampRig, parts)`` like :func:`build_vehicle`.
    """
    from mathutils import Matrix, Vector

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    tops = [o for o in new if o.parent is None or o.parent not in new]
    pts = [o.matrix_world @ Vector(c) for o in new if o.type == "MESH" for c in o.bound_box]
    mn = Vector([min(p[i] for p in pts) for i in range(3)])
    mx = Vector([max(p[i] for p in pts) for i in range(3)])
    size = mx - mn
    s = length_m / max(size.x, size.y)
    centre = (mn + mx) / 2
    fix = (Matrix.Rotation(math.radians(yaw_deg), 4, "Z") @ Matrix.Scale(s, 4)
           @ Matrix.Translation(Vector((-centre.x, -centre.y, -mn.z))))
    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    for o in tops:
        o.matrix_world = fix @ o.matrix_world
        o.parent = root
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in new if o.type == "MESH" for c in o.bound_box]
    mn = Vector([min(p[i] for p in pts) for i in range(3)])
    mx = Vector([max(p[i] for p in pts) for i in range(3)])
    L, W, H = mx.x - mn.x, mx.y - mn.y, mx.z - mn.z
    rig = LampRig(name, lens_tint)
    top = mx.z

    def bbox(o):
        q = [o.matrix_world @ Vector(c) for c in o.bound_box]
        lo = Vector([min(v[i] for v in q) for i in range(3)])
        hi = Vector([max(v[i] for v in q) for i in range(3)])
        return lo, hi

    def cover(g, part, lo, hi, light_dir):
        """Emissive unit slightly larger than the model's own lamp mesh, so it replaces it when lit."""
        size = tuple(max(0.04, (hi[i] - lo[i]) * 1.08) for i in range(3))
        rig.add(g, part, size, tuple((lo[i] + hi[i]) / 2 for i in range(3)), root, light_dir=light_dir)

    meshes = [o for o in new if o.type == "MESH"]
    own_rear = [o for o in meshes if "siren" in o.name.lower()]
    own_bar = [o for o in meshes if "toplight" in o.name.lower() or "lightbar" in o.name.lower()]
    if own_rear or own_bar:
        # The model has its own beacon meshes: put the lamp units exactly on them.
        for o in own_rear:
            lo, hi = bbox(o)
            cover("g0" if (lo.y + hi.y) > 0 else "g1", "rear", lo, hi, (-0.3, 0, 0))
        for o in own_bar:
            lo, hi = bbox(o)
            mid = (lo.y + hi.y) / 2
            cover("g0", "bar", Vector((lo.x, mid, lo.z)), Vector((hi.x, hi.y, hi.z)), (0, 0, 0.1))
            cover("g1", "bar", Vector((lo.x, lo.y, lo.z)), Vector((hi.x, mid, hi.z)), (0, 0, 0.1))
    else:
        # Body width without mirrors: the widest mesh points near the roof.
        upper = [q for q in pts if q.z > mn.z + 0.85 * H]
        Wb = (max(q.y for q in upper) - min(q.y for q in upper)) if upper else W
        for side, g in ((1, "g0"), (-1, "g1")):
            for k in range(2):
                rig.add(g, "bar", (0.22, 0.2, 0.11), (mn.x + 0.68 * L, side * Wb * (0.12 + 0.17 * k), top + 0.02), root,
                        light_dir=(0.0, 0.0, 0.1))
            rig.add(g, "rear", (0.06, 0.2, 0.16), (mn.x + 0.01 * L, side * (Wb * 0.5 - 0.14), top - 0.12), root,
                    light_dir=(-0.3, 0, 0))
    for side, g in ((1, "g2"), (-1, "g3")):
        rig.add(g, "grille", (0.04, 0.14, 0.06), (mx.x + 0.02, side * W * 0.15, 0.22 * H), root, light_dir=(0.3, 0, 0))
    return root, rig, {"dims": (L, W, H), "kind": cls_kind}
