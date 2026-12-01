"""Export procedural Blender emergency and civilian vehicles to OpenUSD (``.usdc``).

Usage::

    blender -b --factory-startup -P sim/blender/export_usd.py -- \
        --out ../dataset_syntetyczny/omniverse_v1/assets_usd [--seed 42]

Each vehicle kind (``ambulance_van``, ``police_sedan``, ``police_van``,
``fire_truck``, ``civilian_sedan``, ``civilian_suv``) is built in an isolated
Blender scene, mesh modifiers are applied so USD consumers receive baked
bevelled geometry, and ``bpy.ops.wm.usd_export`` writes ``<kind>.usdc`` with
materials and point lights preserved. ``asset_manifest.json`` records the
exported USD paths, vehicle class mappings and exact ``lamp_<group>_<part>_<k>``
object names / local bounding boxes for Omniverse Replicator.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.blender.vehicles import GROUPS, VEHICLE_CLASS, build_vehicle  # noqa: E402

VEHICLE_KINDS: tuple[str, ...] = (
    "ambulance_van",
    "police_sedan",
    "police_van",
    "fire_truck",
    "civilian_sedan",
    "civilian_suv",
)


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _apply_mesh_modifiers() -> None:
    for obj in list(bpy.context.scene.objects):
        if obj.type != "MESH" or not obj.modifiers:
            continue
        bpy.context.view_layer.objects.active = obj
        for mod in list(obj.modifiers):
            try:
                bpy.ops.object.modifier_apply(modifier=mod.name)
            except RuntimeError:
                pass


def _world_bbox(root_obj) -> list[float]:
    xs, ys, zs = [], [], []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        if obj != root_obj and obj.parent != root_obj:
            continue
        mat = obj.matrix_world
        for corner in obj.bound_box:
            v = mat @ bpy.mathutils.Vector(corner) if hasattr(bpy, "mathutils") else None
            if v is None:
                from mathutils import Vector

                v = mat @ Vector(corner)
            xs.append(float(v.x))
            ys.append(float(v.y))
            zs.append(float(v.z))
    if not xs:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4),
            round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)]


def _obj_bbox(obj) -> list[float]:
    from mathutils import Vector

    mat = obj.matrix_world
    pts = [mat @ Vector(c) for c in obj.bound_box]
    return [
        round(min(p.x for p in pts), 4),
        round(min(p.y for p in pts), 4),
        round(min(p.z for p in pts), 4),
        round(max(p.x for p in pts), 4),
        round(max(p.y for p in pts), 4),
        round(max(p.z for p in pts), 4),
    ]


def export_all(out_dir: Path, seed: int = 42) -> dict:
    """Export every vehicle kind to ``out_dir/<kind>.usdc`` and write ``asset_manifest.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}
    for idx, kind in enumerate(VEHICLE_KINDS):
        _clear_scene()
        rng = random.Random(seed + idx)
        root, rig, _ = build_vehicle(kind, rng, name="Vehicle")
        # Replace procedural checker nodes with solid stripe colour so USD PreviewSurface exports cleanly
        for mat in bpy.data.materials:
            if not mat.use_nodes:
                continue
            nt = mat.node_tree
            for node in list(nt.nodes):
                if node.type in ("TEX_CHECKER", "TEX_COORD"):
                    nt.nodes.remove(node)
        _apply_mesh_modifiers()
        bpy.context.view_layer.update()

        lamp_groups: dict[str, list[dict]] = {g: [] for g in GROUPS}
        if rig is not None:
            for g in GROUPS:
                for u in rig.units[g]:
                    lamp_groups[g].append({"prim_name": u.name, "bbox_xyz": _obj_bbox(u)})

        usd_path = (out_dir / f"{kind}.usdc").resolve()
        bpy.ops.wm.usd_export(
            filepath=str(usd_path),
            selected_objects_only=False,
            export_materials=True,
            generate_preview_surface=True,
            export_lights=True,
            export_normals=True,
            export_uvmaps=True,
            root_prim_path="/VehicleRoot",
        )
        manifest[kind] = {
            "usd_file": usd_path.name,
            "size_bytes": usd_path.stat().st_size,
            "vehicle_class": VEHICLE_CLASS[kind],
            "is_emergency": rig is not None,
            "root_prim": "/VehicleRoot/Vehicle",
            "bbox_xyz": _world_bbox(root),
            "lamp_groups": lamp_groups,
        }
        print(f"Exported {usd_path.name} ({manifest[kind]['size_bytes']} B)", flush=True)

    manifest_path = out_dir / "asset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    """CLI entry point when invoked via ``blender -b -P sim/blender/export_usd.py -- ...``."""
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("../dataset_syntetyczny/omniverse_v1/assets_usd"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    export_all(args.out, args.seed)


if __name__ == "__main__":
    main()
