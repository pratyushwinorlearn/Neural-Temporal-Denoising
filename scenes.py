"""Three procedural, opaque, rigid-body scene families for the pilot."""

import math

import bpy
from mathutils import Vector


def material(name, rgb, metal=0, roughness=.4):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (*rgb, 1)
    shader.inputs['Metallic'].default_value = metal
    shader.inputs['Roughness'].default_value = roughness
    mat.diffuse_color = (*rgb, 1)
    return mat


def finish(name, mat, bevel=0, smooth=False):
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    if smooth:
        for face in obj.data.polygons:
            face.use_smooth = True
    if bevel:
        modifier = obj.modifiers.new('Rounded edges', 'BEVEL')
        modifier.width, modifier.segments = bevel, 3
        obj.modifiers.new('Weighted shading', 'WEIGHTED_NORMAL')
    return obj


def box(name, xyz, size, mat, bevel=0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=xyz)
    bpy.context.object.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(name, mat, bevel)


def sphere(name, xyz, radius, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=24, radius=radius, location=xyz)
    return finish(name, mat, smooth=True)


def cylinder(name, xyz, radius, depth, mat, vertices=64):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=xyz)
    return finish(name, mat, .025)


def ring(name, xyz, radius, thickness, mat, rotation=(0, 0, 0)):
    bpy.ops.mesh.primitive_torus_add(
        location=xyz, major_segments=64, minor_segments=16,
        major_radius=radius, minor_radius=thickness, rotation=rotation,
    )
    return finish(name, mat, smooth=True)


def aim(obj, point):
    obj.rotation_euler = (Vector(point) - obj.location).to_track_quat('-Z', 'Y').to_euler()


def area(name, xyz, point, color, energy, size):
    bpy.ops.object.light_add(type='AREA', location=xyz)
    lamp = bpy.context.object
    lamp.name = name
    lamp.data.color, lamp.data.energy, lamp.data.size = color, energy, size
    aim(lamp, point)
    return lamp


def camera(scene, xyz, point, lens):
    bpy.ops.object.camera_add(location=xyz)
    scene.camera = bpy.context.object
    scene.camera.data.lens = lens
    aim(scene.camera, point)
    return scene.camera


def animate(owner, attribute, values):
    for frame, value in values:
        setattr(owner, attribute, value)
        owner.keyframe_insert(attribute, frame=frame)


def studio(scene):
    jade = material('Ceramic jade', (.035, .43, .34), .16, .23)
    blue = material('Ink blue', (.017, .055, .14), .15)
    copper = material('Rose copper', (.75, .31, .16), .84, .21)
    cream = material('Ivory stoneware', (.78, .65, .47), 0, .29)
    box('Ink seamless floor', (0, 0, -.15), (30, 30, .3), blue)
    cylinder('Display plinth', (0, 0, .17), 1.45, .34, blue)
    cylinder('Copper trim', (0, 0, .33), 1.47, .05, copper)
    cylinder('Stone riser', (.56, .43, .49), .51, .3, cream)
    ring('Glazed vessel', (.5, .53, 1.29), .57, .23, jade, (1.32, -.23, .22))
    sphere('Ivory insert', (.48, .55, .94), .27, cream)
    bead = sphere('Moving copper orb', (-1.0, -.50, .73), .39, copper)
    stem = cylinder('Foreground occluder', (-.23, -.65, .73), .15, .76, jade)
    ring('Foreground rim', (stem.location.x, stem.location.y, 1.1), .15, .026, copper)
    animate(bead, 'location', [(0, (-1.03, -.54, .74)), (25, (1.00, -.54, .74))])
    cam = camera(scene, (3.95, -6.5, 3.5), (0, 0, .75), 64)
    for frame, x in [(0, 3.95), (25, 2.9)]:
        cam.location = (x, -6.5, 3.5)
        aim(cam, (0, 0, .75))
        cam.keyframe_insert('location', frame=frame)
        cam.keyframe_insert('rotation_euler', frame=frame)
    area('Cool softbox', (-3, -2, 5), (0, 0, .6), (.66, .84, 1), 720, 4.0)
    area('Warm rim', (1, 3, 4), (0, 0, .6), (1, .56, .32), 1050, 2.4)
    area('Reflection panel', (4, -3, 2.5), (0, 0, .7), (1, .89, .73), 310, 2)


def interior(scene):
    clay = material('Terracotta plaster', (.42, .13, .075), 0, .68)
    sand = material('Limestone', (.68, .49, .27), 0, .62)
    teal = material('Petrol lacquer', (.015, .22, .25), .14, .23)
    brass = material('Brushed brass', (.72, .47, .18), .86, .24)
    bark = material('Dark oak', (.14, .065, .027), 0, .52)
    box('Stone floor', (0, 0, -.1), (12, 12, .2), sand)
    box('Rear plaster wall', (0, 2.15, 2.05), (9, .25, 4.1), clay)
    box('Left return', (-2.6, .25, 2.05), (.2, 4, 4.1), clay)
    for i in range(12):
        box(f'Vertical oak slat {i:02}', (-2.35 + i * .13, 1.98, 1.94), (.055, .13, 3.87), bark, .01)
    box('Floating oak shelf', (.15, 1.39, .88), (3.1, .85, .14), bark, .045)
    for x in (-.98, 1.28):
        box('Shelf foot', (x, 1.4, .42), (.17, .53, .84), teal, .035)
    cylinder('Lacquered vase', (.68, 1.24, 1.23), .26, .55, teal)
    ring('Vase lip', (.68, 1.24, 1.51), .21, .05, brass)
    sphere('Reflecting brass globe', (-.45, 1.3, 1.24), .28, brass)
    for i in range(4):
        box(f'Ceramic tile {i}', (-.53 + i * .27, -.35, .008), (.24, 1.65, .016), teal, .004)
    camera(scene, (2.8, -5.1, 2.62), (0, .95, 1.32), 48)
    area('Fixed window', (-1.45, -.8, 3.3), (0, 1.15, .75), (.72, .84, 1), 485, 2.7)
    area('Fixed warm bounce', (3, .5, 3), (.1, 1, 1), (1, .66, .42), 245, 2)


def mechanism(scene):
    graphite = material('Charcoal enamel', (.045, .065, .075), .28)
    silver = material('Satin chrome', (.66, .74, .78), .92, .19)
    orange = material('Vermilion enamel', (.66, .09, .026), .36, .24)
    brass = material('Antique gold', (.66, .41, .11), .79, .28)
    box('Dark sweep', (0, 0, -.12), (30, 30, .24), graphite)
    cylinder('Low instrument stand', (0, 0, .13), 1.33, .26, graphite)
    cylinder('Base rim', (0, 0, .22), 1.35, .05, silver)
    for x in (-.85, .85):
        box('Yoke support', (x, 0, .69), (.20, .32, .95), graphite, .05)
        pin = cylinder('Yoke pivot', (x, -.02, 1.17), .14, .29, silver)
        pin.rotation_euler.y = math.pi / 2
    center = (0, 0, 1.48)
    ring('Fixed outer frame', center, .97, .068, brass, (math.pi / 2, 0, 0))
    rotor = ring('Tilting chrome rotor', center, .72, .077, silver)
    animate(rotor, 'rotation_euler', [(0, (1.03, -.48, 0)), (25, (2.0, .55, .66))])
    ring('Orange gimbal', center, .52, .065, orange, (.58, .62, .22))
    sphere('Central ball', center, .30, brass)
    for i in range(20):
        a = i * math.tau / 20
        tick = box(f'Index mark {i:02}', (.96 * math.cos(a), -.084, 1.48 + .96 * math.sin(a)),
                   (.033, .034, .105), graphite if i % 5 else orange, .004)
        tick.rotation_euler.y = a - math.pi / 2
    camera(scene, (3.3, -6.2, 3.1), (0, 0, 1.18), 63)
    lamp = area('Pulsing amber key', (-3, -3, 4), center, (1, .45, .23), 350, 2.8)
    animate(lamp.data, 'energy', [(0, 220), (13, 610), (25, 340)])
    area('Blue edge', (0, 2.4, 4), center, (.31, .59, 1), 870, 3.1)
    area('White strip reflection', (3, -2.3, 3.1), center, (1, .91, .8), 400, 2)


def fixture(scene):
    white = material('Fixture white', (.6, .6, .6))
    red = material('Fixture coral', (.65, .06, .04))
    cam = camera(scene, (0, 0, 5), (0, 0, 0), 50)
    cam.data.type, cam.data.ortho_scale = 'ORTHO', 4
    box('Calibration backdrop', (0, 0, -.95), (3.5, 3.5, .1), white)
    mover = box('Calibration mover', (0, 0, 0), (1, 1, .3), red)
    animate(mover, 'location', [(1, (-.5, -.25, 0)), (2, (0, 0, 0)), (3, (.25, -.5, 0))])
    area('Fixture lamp', (-1, 1, 4), (0, 0, 0), (1, 1, 1), 250, 2)


BUILDERS = {'studio': studio, 'interior': interior, 'mechanism': mechanism, 'fixture': fixture}
