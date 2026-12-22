"""Blender rendering, silhouette masks, and video compositing."""

import subprocess

import bpy
import cv2
import mujoco
import numpy as np
from mathutils import Matrix, Vector
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull
from skimage.measure import marching_cubes

from cap_ana.robot import RoboPanoptes9DOF
from demos.policy import FPS

ARMS = (("franka", "Franka Panda"), ("robopanoptes", "RoboPanoptes"))
PAPER, GRAPHITE = "#f7f5ef", "#323530"


def framing(grid):
    eye = np.array([1.0, -0.85, 0.42])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    axes = np.stack([right, np.cross(eye, right)])
    xy = ((np.argwhere(grid.grid) + 0.5) * grid.resolution + grid.origin) @ axes.T
    center = (xy.min(0) + xy.max(0)) / 2 @ axes + eye * np.dot(eye, [0.2, 0, 0.3])
    return center, max((np.ptp(xy, 0) + 0.045) / [1, 0.78]) * 1.1, eye


def material(name, rgb, metal=0.0, rough=0.3):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Roughness"].default_value = rough
    return mat


def mesh(name, vertices, faces, mat):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices.tolist(), [], faces.tolist())
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(mat)
    data.polygons.foreach_set("use_smooth", [True] * len(data.polygons))
    return obj


def rig(arm, tool=None):
    white = material("Porcelain", (0.79, 0.84, 0.91), 0.16)
    dark = material("Graphite", (0.018, 0.026, 0.045), 0.52)
    graphite = material("RoboPanoptes", (0.12, 0.135, 0.145), 0.32)
    blue = material("Teal", (0.008, 0.35, 0.44), 0.45)
    parts, m, d = {}, arm.model, arm.data
    snake = isinstance(arm, RoboPanoptes9DOF)
    for j in range(m.ngeom):
        if m.geom_group[j] == 3 or m.geom_type[j] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        k = m.geom_dataid[j]
        v, f, mid = m.mesh_vertadr[k], m.mesh_faceadr[k], m.geom_matid[j]
        rgb = m.mat_rgba[mid, :3] if mid >= 0 else m.geom_rgba[j, :3]
        mat = graphite if snake else blue if np.ptp(rgb) > 0.25 else dark if rgb.mean() < 0.35 else white
        obj = mesh(m.mesh(k).name, m.mesh_vert[v:v + m.mesh_vertnum[k]], m.mesh_face[f:f + m.mesh_facenum[k]], mat)
        if snake:
            obj.name = m.body(m.geom_bodyid[j]).name
            obj.data.set_sharp_from_angle(angle=np.deg2rad(40.0))
        parts[j] = obj

    def transforms(q):
        arm.set_joints(q)
        for j, obj in parts.items():
            yield obj, d.geom_xpos[j], Matrix(d.geom_xmat[j].reshape(3, 3)).to_quaternion()

    return tool(arm, transforms) if tool else transforms


def setup(arm, grid, trajectory, *, tool=None, height=422, samples=3):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x, scene.render.resolution_y = 540, height
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    scene.render.film_transparent = True
    scene.render.fps = FPS
    scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.max_bounces = samples, True, 3
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Softbox")
    scene.world.color = (0.42, 0.49, 0.63)
    center, span, eye = framing(grid)
    bpy.ops.object.camera_add(location=center + eye * 3)
    cam = scene.camera = bpy.context.object
    cam.rotation_euler = Vector(-eye).to_track_quat("-Z", "Y").to_euler()
    cam.data.type, cam.data.ortho_scale = "ORTHO", span
    for p, power, size, color in [
        ((-0.6, -1.3, 1.9), 60, 1.4, (1, 0.91, 0.8)),
        ((1.6, -0.3, 1), 28, 1.2, (0.76, 0.87, 1)),
        ((-0.2, 1.2, 1.4), 85, 0.9, (0.7, 0.9, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=p)
        light = bpy.context.object
        light.rotation_euler = Vector(center - p).to_track_quat("-Z", "Y").to_euler()
        light.data.energy, light.data.size, light.data.color = power, size, color
    transforms = rig(arm, tool)
    for frame, q in enumerate(trajectory, 1):
        for ob, pos, rot in transforms(q):
            ob.rotation_mode = "QUATERNION"
            if rot.dot(ob.rotation_quaternion) < 0:
                rot.negate()
            ob.location, ob.rotation_quaternion = pos, rot
            ob.keyframe_insert("location", frame=frame)
            ob.keyframe_insert("rotation_quaternion", frame=frame)
    scene.frame_end = len(trajectory)
    return scene, transforms


def pose_masks(folder, arm, cam, transforms, name, runs, flags_by_frame, height):
    view = np.array(cam.matrix_world.inverted())[:2]
    view *= np.array([[1], [-1]]) * 540 / cam.data.ortho_scale
    view[:, 3] += [270, height / 2]
    parts = {}
    for obj, _, _ in transforms(arm.q_home):
        pieces = []
        for ob in [obj] if obj.type == "MESH" else obj.children:
            v = np.array([p.co[:] for p in ob.data.vertices])
            if ob.parent:
                local = np.array(ob.matrix_local)
                v = v @ local[:3, :3].T + local[:3, 3]
            if len(v) > 100:
                v = v[ConvexHull(v, qhull_options="QJ").vertices]
            pieces.append(v)
        parts[obj.name] = pieces
    mask = np.zeros((height, 540), np.uint8)
    for t, poses in enumerate(runs.transpose(1, 0, 2)):
        counts = np.zeros((3, height, 540), np.uint8)
        for flag, q in zip(flags_by_frame[:, t], poses):
            if flag < 0:
                continue
            mask.fill(0)
            for ob, pos, rot in transforms(q):
                mat = view[:, :3] @ np.array(rot.to_matrix())
                shift = view[:, :3] @ pos + view[:, 3]
                for v in parts[ob.name]:
                    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(v @ mat.T + shift).astype(np.int32)), 1)
            counts[int(flag)] += mask
            counts[2] += cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, None)
        Image.fromarray(counts.transpose(1, 2, 0)).save(folder / f"{name}_mask{t}.png", compress_level=1)


def render_passes(scene, transforms, cache, name, arm, grid, poses, flags, *, shell_samples=4):
    """Render the arm, predicted shell, and trajectory masks."""
    height = scene.render.resolution_y
    scene.render.filepath = str(cache / f"{name}_")
    bpy.ops.render.render(animation=True)
    scene.frame_set(1)
    for obj in scene.objects:
        if obj.type == "MESH":
            obj.hide_render = True
    field = gaussian_filter(np.pad(grid.grid.astype(float), 3), 0.85)
    v, f, _, _ = marching_cubes(field, 0.5, gradient_direction="ascent")
    mesh("Shell", grid.origin + (v - 2.5) * grid.resolution, f, material("Lagoon", (0.018, 0.42, 0.49), 0.25, 0.28))
    scene.cycles.samples = shell_samples
    scene.render.resolution_x, scene.render.resolution_y = 1080, 1080 if height == 540 else round(1080 * 0.78)
    scene.render.filepath = str(cache / f"{name}_shell.png")
    bpy.ops.render.render(write_still=True)
    pose_masks(cache, arm, scene.camera, transforms, name, poses, flags, height)


def background(cache, name):
    shell = Image.open(cache / f"{name}_shell.png").convert("RGBA")
    alpha = shell.getchannel("A")
    base = Image.new("RGB", shell.size, PAPER)
    base.paste(ImageOps.colorize(shell.convert("L"), "#adbcb1", "#f1f2e7"), mask=alpha.point(lambda v: v * 0.76))
    base.paste("#738377", (0, 0, *base.size), ImageChops.subtract(alpha, alpha.filter(ImageFilter.MinFilter(5))))
    return base.resize((540, 540 if shell.width == shell.height else 422), Image.Resampling.LANCZOS)


def panel(cache, name, t, base):
    img = base.copy()
    a, b, edge = Image.open(cache / f"{name}_mask{t}.png").split()
    for ch, color in ((a, "#447269"), (b, "#bf6035")):
        img.paste(color, (0, 0, *img.size), ch.point(lambda x: min(155, x**0.6 * 68)))
    img.paste("#47483d", (0, 0, *img.size), edge.point(lambda x: min(140, x * 64)))
    pose = Image.open(cache / f"{name}_{t + 1:04d}.png").convert("RGBA")
    alpha = pose.getchannel("A")
    img.paste("#393931", (0, 3, img.width, img.height + 3), alpha.filter(ImageFilter.GaussianBlur(5)).point(lambda x: x * 0.25))
    img.paste(pose, mask=alpha)
    return img


def film(demo, cache, frame_count):
    template = Image.new("RGB", (1920, 864), PAPER)
    draw = ImageDraw.Draw(template)
    draw.line((613, 50, 613, 814), "#d4d1c7", 2)
    code = demo.source.splitlines()
    lines = code[code.index("") + 1:]
    code_font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 23)
    label_font = ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc", 30, index=2)
    spacing = min(35, 800 // len(lines))
    top = (template.height - spacing * len(lines)) // 2
    for i, line in enumerate(lines):
        draw.text((42, top + i * spacing), line, font=code_font, fill=GRAPHITE, anchor="lt")
    layers = {name: background(cache, name) for name, _ in ARMS}
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", "1920x864", "-framerate", str(FPS), "-i", "-", "-c:v", "libx264",
        "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(demo.dest / f"{demo.src.stem}.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for t in range(1, frame_count):
            img = template.copy()
            d = ImageDraw.Draw(img)
            for j, (name, title) in enumerate(ARMS):
                x = 628 + j * 642
                im = panel(cache, name, t, layers[name])
                h = round(642 * im.height / im.width)
                y = (784 - h) // 2
                img.paste(im.resize((642, h), Image.Resampling.LANCZOS), (x, y))
                d.text((x + 321, y + h + 33), title, font=label_font, fill=GRAPHITE, anchor="mt")
            p.stdin.write(img.tobytes())
    if p.returncode:
        raise RuntimeError("Video encoding failed")
