"""Non-prehensile parcel sorting on an indexed conveyor."""

import numpy as np

from cap_ana.robot import Franka7DOF, RoboPanoptes9DOF
from demos.policy import MOVE_FRAMES, ease

BELT_CENTER = (0.575, 0, 0.063)
BELT_SIZE = (0.475, 0.19, 0.014)
BELT = BELT_CENTER[2] + BELT_SIZE[2] / 2
BLADE_DEPTH, BLADE_HALF, HALF_SPAN = 0.165, 0.008, 0.065


class Sweeper:
    """A wrist adapter holds a vertical blade parallel to the X axis."""

    tool_low = np.array([[-0.018, -0.018, -0.11], [-HALF_SPAN, -BLADE_HALF, -BLADE_DEPTH]])
    tool_high = np.array([[0.018, 0.018, 0], [HALF_SPAN, BLADE_HALF, -0.09]])


class Panda(Sweeper, Franka7DOF):
    pass


class Modular(Sweeper, RoboPanoptes9DOF):
    ik_substeps = 2


def box(name, pos, size, mat, parent=None):
    import bpy

    bpy.ops.mesh.primitive_cube_add(size=1)
    obj = bpy.context.object
    obj.name, obj.parent, obj.location = name, parent, pos
    obj.data.materials.append(mat)
    for v in obj.data.vertices:
        v.co[:] = np.array(v.co[:]) * size
    return obj


def paddle(arm, transforms):
    import bpy
    from mathutils import Quaternion
    from demos.blender import material

    mount = bpy.data.objects.new("Adapter", None)
    bpy.context.collection.objects.link(mount)
    box("Stem", (0, 0, -0.055), (0.031, 0.029, 0.11), material("Oxide", (0.038, 0.045, 0.048), 0.35), mount)
    box("Blade", (0, 0, -0.1275), (2 * HALF_SPAN, 2 * BLADE_HALF, 0.075), material("Pusher", (0.92, 0.31, 0.036), 0.16), mount)

    def update(q):
        for obj, pos, rot in transforms(q):
            if obj.name.startswith("finger_"):
                obj.hide_render = True
                obj.hide_set(True)
            else:
                yield obj, pos, rot
        yield mount, arm.tip(q), Quaternion()

    return update


def station(arm, sizes, sides):
    import bpy
    from demos.blender import material

    steel = material("Steel", (0.45, 0.49, 0.5), 0.63)
    belt = material("Belt", (0.085, 0.115, 0.125), 0, 0.78)
    graphite = material("Frame", (0.043, 0.056, 0.064), 0.4)
    crate = material("Kraft", (0.64, 0.33, 0.12), 0, 0.74)
    accents = [material("Jade", (0.07, 0.41, 0.32)), material("Vermilion", (0.8, 0.21, 0.06))]
    if isinstance(arm, Modular):
        x, y, h = arm.model.body("base").pos
        box("Pedestal", (x, y, h / 2), (0.085, 0.085, h), steel)
    else:
        box("Plinth", (0, 0, -0.013), (0.205, 0.205, 0.026), graphite)
    box("Infeed frame", (0.575, 0, 0.027), (0.475, 0.202, 0.067), steel)
    box("Infeed belt", BELT_CENTER, BELT_SIZE, belt)
    for side, paint in zip((1, -1), accents):
        box("Outfeed", (0.425, side * 0.29, BELT / 2), (0.182, 0.39, BELT), graphite)
        box("Route stripe", (0.425, side * 0.29, BELT + 0.002), (0.19, 0.39, 0.004), paint)
    parcels = []
    for i, ((w, h), side) in enumerate(zip(sizes, sides)):
        parcel = bpy.data.objects.new(f"Parcel {i + 1}", None)
        bpy.context.collection.objects.link(parcel)
        box("Carton", (0, 0, h / 2), (0.107, w, h), crate, parcel)
        box("Route", (0, 0, h + 0.001), (0.024, w * 0.85, 0.002), accents[side < 0], parcel)
        parcels.append(parcel)
    return parcels


def conveyor_timeline(n):
    repeats = np.ones(n, dtype=int)
    repeats[MOVE_FRAMES:-1:3 * MOVE_FRAMES] += MOVE_FRAMES
    return np.repeat(np.arange(n), repeats)


def parcel_centres(tips, width, side, item):
    t = np.arange(len(tips)) / MOVE_FRAMES
    feed = ease(np.clip(t - 1, 0, 1)) + ease(np.clip(t - 5, 0, 1))
    x = 0.425 + 0.16 * np.maximum(0, item + 1 - feed)
    start = (item * 4 + 2) * MOVE_FRAMES
    finish = start + MOVE_FRAMES
    progress = np.zeros(len(t))
    progress[start:finish + 1] = np.maximum.accumulate(
        np.maximum(0, side * tips[start:finish + 1, 1] + BLADE_HALF + width / 2)
    )
    progress[finish + 1:] = progress[finish]
    progress += 0.15 * ease(np.clip(t - (item * 4 + 3), 0, 1))
    return np.column_stack([x, side * progress, np.full(len(t), BELT)])


def render(demo, cache, name, arm):
    from mathutils import Vector
    from demos.blender import render_passes, setup

    grid, ref, poses, flags = demo.prepare(arm, fixed=True)
    frames = conveyor_timeline(len(ref))
    ref_timed = ref[frames]
    scene, transforms = setup(arm, grid, ref_timed, tool=paddle, height=540, samples=4)
    cam = scene.camera
    target = Vector((0.31, 0.036, 0.38 if isinstance(arm, Panda) else 0.17))
    delta = Vector((2.7, -0.91, 1.67))
    cam.location = target + delta
    cam.rotation_euler = (-delta).to_track_quat("-Z", "Y").to_euler()
    cam.data.ortho_scale = 1.26 if isinstance(arm, Panda) else 1.12
    sizes = [(0.14, 0.074) if wide else (0.09, 0.058) for wide in demo.reference["wide"]]
    sides = [1 if east else -1 for east in demo.reference["east"]]
    tips = np.array([arm.tip(q) for q in ref_timed])
    for i, (parcel, (w, _), side) in enumerate(zip(station(arm, sizes, sides), sizes, sides)):
        for frame, pos in enumerate(parcel_centres(tips, w, side, i), 1):
            parcel.location = pos
            parcel.keyframe_insert("location", frame=frame)
    render_passes(scene, transforms, cache, name, arm, grid, poses[:, frames], flags[:, frames])
    return len(frames)
