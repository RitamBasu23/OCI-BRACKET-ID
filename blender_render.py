"""
blender_render.py — ARB Bracket Identification System
======================================================
Blender 5.1 Cycles renderer for 4 demo brackets.
Generates YOLO-annotated training images with randomised materials,
lighting, and backgrounds.

Usage:
    blender --background --python blender_render.py

Output:
    data/blender_renders/images/train/<pn>_el<el>_az<az>.jpg
    data/blender_renders/labels/train/<pn>_el<el>_az<az>.txt
"""

import math
import random
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector, Euler
from bpy_extras.object_utils import world_to_camera_view

# ── CONFIG ────────────────────────────────────────────────────────────────────

_HERE = Path(__file__).parent

model_to_id = {
    '3750590':  12,
    '3757047':  22,
    '3759706R': 26,
    '4601064':  29,
}

IMG_DIR      = _HERE / 'data' / 'blender_renders' / 'images' / 'train'
LBL_DIR      = _HERE / 'data' / 'blender_renders' / 'labels' / 'train'
BG_DIR       = _HERE / 'data' / 'backgrounds'

TOTAL_ANGLES = 72
ELEVATIONS   = [15, 30, 45, 60, 75]
SAMPLES      = 64
RESOLUTION   = 640
RADIUS       = 0.3   # nominal orbit radius


# ── GPU SETUP ─────────────────────────────────────────────────────────────────

def enable_gpu():
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'CUDA'
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = True
    bpy.context.scene.cycles.device = 'GPU'
    print('[GPU] CUDA enabled')


# ── SCENE UTILS ───────────────────────────────────────────────────────────────

def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for block in list(bpy.data.meshes):     bpy.data.meshes.remove(block)
    for block in list(bpy.data.materials):  bpy.data.materials.remove(block)
    for block in list(bpy.data.lights):     bpy.data.lights.remove(block)
    for block in list(bpy.data.cameras):    bpy.data.cameras.remove(block)


# ── STL IMPORT ────────────────────────────────────────────────────────────────

def import_stl(stl_path: str):
    bpy.ops.object.select_all(action='DESELECT')
    try:
        bpy.ops.wm.stl_import(filepath=stl_path)
    except AttributeError:
        bpy.ops.import_mesh.stl(filepath=stl_path)
    return bpy.context.selected_objects[0]


# ── MESH CLEANUP ──────────────────────────────────────────────────────────────

def cleanup_mesh(bracket):
    bpy.context.view_layer.objects.active = bracket
    bracket.select_set(True)

    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=0.0001)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.mesh.faces_shade_flat()
    bpy.ops.object.mode_set(mode='OBJECT')

    # Auto smooth — Blender 5.1 compatible
    try:
        bracket.data.use_auto_smooth = True
        bracket.data.auto_smooth_angle = math.radians(35)
    except AttributeError:
        mod = bracket.modifiers.new(name='Smooth by Angle', type='NODES')
        ng  = bpy.data.node_groups.get('Smooth by Angle')
        if ng:
            mod.node_group = ng

    # Centre on geometry bounds, move to world origin
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
    bracket.location = Vector((0.0, 0.0, 0.0))

    # Scale so longest dimension = 0.1 m
    dims    = bracket.dimensions
    max_dim = max(dims.x, dims.y, dims.z)
    if max_dim > 1e-6:
        s = 0.1 / max_dim
        bracket.scale = Vector((s, s, s))

    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)


# ── MATERIAL ──────────────────────────────────────────────────────────────────

def setup_material(bracket):
    bracket.data.materials.clear()
    mat = bpy.data.materials.new(name='BracketMat')
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    bsdf   = nodes.new('ShaderNodeBsdfPrincipled')
    output = nodes.new('ShaderNodeOutputMaterial')
    links.new(bsdf.outputs[0], output.inputs[0])

    if random.random() < 0.5:
        # Glossy black
        shade = random.uniform(0.02, 0.06)
        bsdf.inputs['Base Color'].default_value = (shade, shade, shade, 1.0)
        bsdf.inputs['Roughness'].default_value  = random.uniform(0.3, 0.5)
        bsdf.inputs['Metallic'].default_value   = random.uniform(0.0, 0.2)
    else:
        # Metallic silver
        shade = random.uniform(0.4, 0.6)
        bsdf.inputs['Base Color'].default_value = (shade, shade, shade, 1.0)
        bsdf.inputs['Roughness'].default_value  = random.uniform(0.2, 0.4)
        bsdf.inputs['Metallic'].default_value   = random.uniform(0.6, 1.0)

    bracket.data.materials.append(mat)


# ── LIGHTING ──────────────────────────────────────────────────────────────────

def setup_lighting():
    for obj in list(bpy.data.objects):
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj, do_unlink=True)

    # Sun
    bpy.ops.object.light_add(type='SUN', location=(1.0, -1.0, 1.0))
    sun = bpy.context.object
    sun.rotation_euler = Euler((math.radians(45), 0.0, math.radians(45)), 'XYZ')
    sun.data.energy    = random.uniform(0.05, 0.15)

    # 3 area lights
    COLOR_PRESETS = {
        'warm':    (1.0, 0.9, 0.7),
        'cool':    (0.7, 0.8, 1.0),
        'neutral': (1.0, 1.0, 1.0),
    }
    for _ in range(3):
        pos = (
            random.uniform(-2.0, 2.0),
            random.uniform(-2.0, 2.0),
            random.uniform(0.5,  2.0),
        )
        bpy.ops.object.light_add(type='AREA', location=pos)
        area = bpy.context.object
        direction = -Vector(pos).normalized()
        area.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
        area.data.energy = random.uniform(0.05, 0.3)
        area.data.size   = random.uniform(0.5,  1.5)
        area.data.color  = random.choice(list(COLOR_PRESETS.values()))


# ── BACKGROUND ────────────────────────────────────────────────────────────────

def load_bg_paths():
    if not BG_DIR.exists():
        return []
    exts = {'.jpg', '.jpeg', '.png', '.exr', '.hdr'}
    return [str(p) for p in BG_DIR.iterdir() if p.suffix.lower() in exts]


def setup_background(bg_paths):
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new('World')
        bpy.context.scene.world = world

    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    bg_node  = nt.nodes.new('ShaderNodeBackground')
    out_node = nt.nodes.new('ShaderNodeOutputWorld')
    nt.links.new(bg_node.outputs[0], out_node.inputs[0])

    if not bg_paths:
        bg_node.inputs['Color'].default_value = (0.4, 0.4, 0.4, 1.0)
        return

    bg_path = random.choice(bg_paths)
    ext     = Path(bg_path).suffix.lower()

    try:
        img = bpy.data.images.load(bg_path, check_existing=True)
    except Exception:
        bg_node.inputs['Color'].default_value = (0.4, 0.4, 0.4, 1.0)
        return

    if ext in ('.exr', '.hdr'):
        tex   = nt.nodes.new('ShaderNodeTexEnvironment')
        tex.image = img
        coord = nt.nodes.new('ShaderNodeTexCoord')
        mapp  = nt.nodes.new('ShaderNodeMapping')
        mapp.inputs['Rotation'].default_value[2] = random.uniform(0, 2 * math.pi)
        nt.links.new(coord.outputs['Generated'], mapp.inputs['Vector'])
        nt.links.new(mapp.outputs['Vector'],     tex.inputs['Vector'])
        nt.links.new(tex.outputs['Color'],        bg_node.inputs['Color'])
    else:
        tex   = nt.nodes.new('ShaderNodeTexImage')
        tex.image = img
        coord = nt.nodes.new('ShaderNodeTexCoord')
        nt.links.new(coord.outputs['Window'], tex.inputs['Vector'])
        nt.links.new(tex.outputs['Color'],    bg_node.inputs['Color'])


# ── CAMERA RIG ────────────────────────────────────────────────────────────────

def setup_camera_rig():
    """Create camera parented to empty at origin."""
    bpy.ops.object.empty_add(type='PLAIN_AXES', location=(0.0, 0.0, 0.0))
    empty = bpy.context.object
    empty.name = 'CameraRig'

    bpy.ops.object.camera_add()
    camera = bpy.context.object
    camera.name = 'RenderCamera'
    camera.parent = empty
    camera.matrix_parent_inverse = empty.matrix_world.inverted()
    camera.data.lens = 50

    bpy.context.scene.camera = camera
    return empty, camera


def set_camera_pose(empty, camera, elevation_deg, azimuth_deg, dist):
    """
    Position camera to orbit origin at given elevation, azimuth and distance.
    Uses spherical coords: elevation via empty X rotation, azimuth via empty Z rotation.
    Since empty has no transform, camera local position equals world position.
    """
    el = math.radians(elevation_deg)
    az = math.radians(azimuth_deg)

    cam_x = dist * math.cos(el) * math.sin(az)
    cam_y = -dist * math.cos(el) * math.cos(az)
    cam_z = dist * math.sin(el)

    camera.location = Vector((cam_x, cam_y, cam_z))

    # Point camera -Z axis at origin
    direction = -camera.location.normalized()
    camera.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()

    # Set empty rotation for UI clarity
    empty.rotation_euler = Euler(
        (math.radians(elevation_deg), 0.0, math.radians(azimuth_deg)), 'XYZ'
    )


# ── RENDER SETUP ──────────────────────────────────────────────────────────────

def configure_render(scene):
    scene.render.engine                    = 'CYCLES'
    scene.cycles.samples                   = SAMPLES
    scene.cycles.use_denoising            = True
    scene.cycles.sample_clamp_indirect    = 1.0
    scene.cycles.sample_clamp_direct      = 1.0
    scene.render.resolution_x             = RESOLUTION
    scene.render.resolution_y             = RESOLUTION
    scene.render.resolution_percentage    = 100
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality   = 100


# ── YOLO ANNOTATION ───────────────────────────────────────────────────────────

def get_yolo_label(scene, camera_obj, bracket, class_id):
    bpy.context.view_layer.update()
    corners    = [bracket.matrix_world @ Vector(c) for c in bracket.bound_box]
    cam_coords = [world_to_camera_view(scene, camera_obj, c) for c in corners]

    xs = [c.x for c in cam_coords]
    ys = [c.y for c in cam_coords]

    min_x = max(0.0, min(xs));  max_x = min(1.0, max(xs))
    min_y = max(0.0, min(ys));  max_y = min(1.0, max(ys))

    cx = (min_x + max_x) / 2.0
    cy = 1.0 - (min_y + max_y) / 2.0   # flip Y — image origin is top-left
    w  = max_x - min_x
    h  = max_y - min_y

    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    db_path = _HERE / 'brackets.json'
    if not db_path.exists():
        print(f'ERROR: {db_path} not found. Run: python run_pipeline.py build_db')
        sys.exit(1)

    brackets = {b['part_number']: b
                for b in json.loads(db_path.read_text(encoding='utf-8'))}

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    LBL_DIR.mkdir(parents=True, exist_ok=True)

    bg_paths = load_bg_paths()
    print(f'[BG] {len(bg_paths)} background image(s) found in {BG_DIR}')

    scene = bpy.context.scene
    enable_gpu()
    configure_render(scene)

    if scene.world is None:
        scene.world = bpy.data.worlds.new('World')

    total_brackets = len(model_to_id)
    total_per_bracket = TOTAL_ANGLES * len(ELEVATIONS)

    for b_idx, (pn, class_id) in enumerate(model_to_id.items(), 1):
        if pn not in brackets or not brackets[pn].get('stl_path'):
            print(f'[{b_idx}/{total_brackets}] {pn} — no STL in database, skipping')
            continue

        stl_path = brackets[pn]['stl_path']
        print(f'\n[{b_idx}/{total_brackets}] {pn} (Class {class_id})'
              f' — {total_per_bracket} renders')

        clear_scene()
        bracket = import_stl(stl_path)
        cleanup_mesh(bracket)
        empty, camera = setup_camera_rig()

        render_idx = 0

        for elevation in ELEVATIONS:
            for az_step in range(TOTAL_ANGLES):
                azimuth    = az_step * (360.0 / TOTAL_ANGLES)
                render_idx += 1

                stem     = f"{pn}_el{elevation:02d}_az{azimuth:06.2f}"
                img_path = IMG_DIR / f"{stem}.jpg"
                lbl_path = LBL_DIR / f"{stem}.txt"

                if lbl_path.exists():
                    continue   # resume support — skip already rendered

                dist = random.uniform(0.2, 0.6)
                set_camera_pose(empty, camera, elevation, azimuth, dist)
                setup_material(bracket)
                setup_lighting()
                setup_background(bg_paths)

                scene.render.filepath = str(img_path)
                bpy.ops.render.render(write_still=True)

                label = get_yolo_label(scene, camera, bracket, class_id)
                lbl_path.write_text(label)

                print(f"  [{b_idx}/{total_brackets}] {pn} (Class {class_id})"
                      f" — angle {render_idx}/{total_per_bracket}")

    print(f'\n[DONE] Blender rendering complete.')
    print(f'  Images → {IMG_DIR}')
    print(f'  Labels → {LBL_DIR}')


if __name__ == '__main__':
    main()
