"""Original scene layouts and deterministic, within-family variants."""

import math
import random

import bpy
from mathutils import Vector

from ntd.pilot_scenes import BUILDERS, aim, animate, area, box, camera, cylinder, material, ring, sphere


def ground(name, mat):
    return box(name, (0, 0, -.12), (32, 32, .24), mat)


def greenhouse(s, rng):
    sand = material('Gravel', (.36, .28, .17), roughness=.8)
    iron = material('Painted iron', (.032, .115, .106), .48, .3)
    green = material('Jade foliage', (.09, .32, .075), roughness=.41)
    bright = material('New leaves', (.25, .48, .09), roughness=.49)
    clay = material('Terra cotta', (.53, .21, .09), roughness=.65)
    ground('Gravel bed', sand)
    box('Potting bench', (0, .45, .56), (4.9, 1.1, .13), iron, .055)
    for x in (-2, 2):
        box('Bench leg', (x, .45, .27), (.12, .82, .54), iron, .025)
    for i in range(9):
        x = -3.2 + i * .8
        box('Window upright', (x, 1.9, 1.8), (.064, .085, 3.6), iron)
    for z in (.45, 1.8, 3.4):
        box('Window rail', (0, 1.9, z), (6.4, .085, .067), iron)
    movers = []
    for i in range(5):
        x = (i - 2) * .85
        y = .45 + rng.uniform(-.2, .2)
        cylinder('Clay planter', (x, y, .75), .27, .28, clay)
        ring('Planter lip', (x, y, .89), .255, .033, clay)
        for j in range(5):
            a = j * math.tau / 5 + rng.random() * .4
            leaf = sphere('Leaf', (x + .18 * math.cos(a), y + .18 * math.sin(a), 1.17 + rng.random() * .39), .24,
                          bright if j % 2 else green)
            leaf.scale = (.37, .72, 1.73)
            leaf.rotation_euler = (.65 * math.sin(a), .75 * math.cos(a), a)
            if i in (1, 2, 3):
                movers.append(leaf)
    camera(s, (2.65, -6.7, 2.4), (0, .65, 1.25), 41)
    key = area('Morning backlight', (-2, 2.1, 4), (0, 0, 1), (1, .79, .46), 1250, 3.4)
    area('Cool roof fill', (2, -1.7, 4), (0, 0, .8), (.57, .79, 1), 450, 4)
    return movers, key


def industrial(s, rng):
    concrete = material('Warehouse concrete', (.25, .28, .29), roughness=.73)
    blue = material('Steel uprights', (.05, .165, .26), .42, .36)
    orange = material('Safety enamel', (.7, .23, .04), .36, .37)
    silver = material('Machined steel', (.52, .64, .69), .9, .27)
    ground('Concrete loading lane', concrete)
    box('Rear wall', (0, 5, 2.5), (11, .22, 5), concrete)
    for side in (-1, 1):
        for i in range(6):
            y = -2.5 + i * 1.5
            box('Rack upright', (side * 1.48, y, 1.6), (.15, .17, 3.2), blue)
            for z in (.65, 1.47, 2.49):
                box('Rack shelf', (side * 2.05, y + .48, z), (1.22, 1.15, .09), blue)
                if rng.random() < .82:
                    w = rng.uniform(.26, .54)
                    box('Pallet container', (side * 1.97, y + .39, z + .24), (w, .42, .41), orange if i % 2 else silver, .035)
        for i in range(10):
            box('Lane dash', (side * 1.08, -4 + i * .9, .012), (.075, .46, .023), orange)
    trolley = box('Low transfer shuttle', (-.45, .45, .33), (1.03, .77, .65), orange, .075)
    load = sphere('Reflective load', (-.45, .45, .98), .34, silver)
    camera(s, (.28, -5.65, 1.58), (0, 2.8, 1.17), 32)
    key = area('Aisle panel', (-.8, .2, 3.8), (0, 1, 0), (.74, .86, 1), 930, 2.7)
    area('Loading door', (1, 4, 3.6), (0, .5, 1), (1, .7, .46), 960, 2.65)
    return [trolley, load], key


def mobiles(s, rng):
    pale = material('Gallery plaster', (.49, .48, .52), roughness=.66)
    gold = material('Brass', (.68, .4, .13), .77, .23)
    black = material('Anodized aluminum', (.035, .04, .051), .72, .28)
    coral = material('Opaque coral glass', (.65, .095, .14), .26, .19)
    ground('Gallery floor', pale)
    box('Exhibition backdrop', (0, 2.1, 2), (10, .2, 4), pale)
    sway = []
    for i in range(6):
        x = (i - 2.5) * .57
        y = rng.uniform(-.2, .55)
        z = 1.05 + .29 * (i % 4) + rng.uniform(-.14, .14)
        box('Suspension filament', (x, y, (z + 3.7) / 2), (.013, .013, 3.7 - z), black)
        arm = box('Pivoting arm', (x, y, z), (.85, .065, .062), gold, .012)
        counter = sphere('Counterweight', (x - .33, y, z - .12), .18, black)
        halo = ring('Enamel pendant', (x + .3, y, z - .17), .25, .064, coral if i % 2 else gold,
                    (math.pi / 2, i * .12, .16))
        sway += [arm, counter, halo]
    camera(s, (2.0, -5.9, 2.4), (0, .18, 1.73), 45)
    key = area('Gallery key', (-3, -2, 3.7), (0, .2, 1.5), (1, .72, .59), 580, 2.35)
    area('Silver fill', (2, 0, 3.9), (0, .1, 1.5), (.67, .82, 1), 670, 2.8)
    return sway, key


def arcade(s, rng):
    stone = material('Buff limestone', (.53, .37, .20), roughness=.7)
    shade = material('Rose stucco', (.44, .20, .134), roughness=.69)
    navy = material('Cobalt ceramics', (.045, .15, .30), .13, .27)
    ivory = material('Pale glazed tile', (.65, .57, .37), .13, .37)
    bronze = material('Pond bronze', (.62, .29, .12), .76, .2)
    ground('Limestone square', stone)
    box('Deep loggia wall', (0, 4.25, 2), (12, .19, 4), shade)
    for i in range(7):
        x = (i - 3) * 1.54
        cylinder('Arcade column', (x, 2.1, 1.5), .17, 3.0, stone, 32)
        box('Column capital', (x, 2.1, 2.36), (.44, .52, .23), stone, .04)
        box('Column plinth', (x, 2.1, .15), (.47, .52, .3), stone, .04)
        if i < 6:
            for j in range(9):
                a = j * math.pi / 8
                arch = box('Arch masonry', (x + .77 + .77 * math.cos(a), 2.1, 2.37 + .77 * math.sin(a)),
                           (.30, .37, .205), stone if j % 2 else ivory, .026)
                arch.rotation_euler.y = -a
    box('Arcade cornice', (0, 2.1, 3.42), (10.75, .54, .28), stone, .044)
    for row in range(5):
        for col in range(7):
            box('Courtyard mosaic', ((col - 3) * .44, -.72 + (row - 2) * .44, .023),
                (.427, .427, .046), navy if (row + col) % 2 else ivory, .007)
    cylinder('Fountain base', (.55, .52, .16), .71, .32, navy)
    ring('Fountain lip', (.55, .52, .32), .65, .063, ivory)
    sphere('Bronze fountain ornament', (.55, .52, .59), .28 + rng.random() * .07, bronze)
    mover = sphere('Rolling glazed sphere', (-1.28, -.9, .32), .31, navy)
    camera(s, (2.9, -6.9, 2.57), (0, .62, 1.43), 44)
    key = area('Sunlit courtyard', (-3.6, -1, 5.7), (0, 1.2, 0), (1, .78, .49), 1800, 1.8)
    area('Open sky', (1.4, 0, 6), (0, 1, 0), (.53, .72, 1), 550, 5)
    return [mover], key


def courtyard(s, rng):
    slate = material('Midnight slate', (.047, .061, .081), .12, .48)
    blue = material('Wet blue ceramic', (.02, .076, .12), .55, .18)
    warm = material('Amber enamel', (.55, .33, .095), .34, .33)
    silver = material('Glossy sculpted metal', (.67, .75, .83), .94, .12)
    ground('Slate courtyard', slate)
    s.world.node_tree.nodes.get('Background').inputs['Strength'].default_value = .14
    box('Rear concrete wall', (0, 3.05, 1.9), (12, .22, 3.8), slate)
    for i in range(9):
        x = -3.4 + i * .85
        box('Wall pilaster', (x, 2.89, 1.76), (.14, .24, 3.5), slate, .027)
        box('Drainage strip', (x, .87, .015), (.46, 2.5, .026), blue)
    for x in (-2.2, 2.2):
        box('Lantern column', (x, .45, .91), (.34, .39, 1.82), slate, .025)
        box('Lantern housing', (x, .45, 1.89), (.42, .47, .174), warm, .035)
    basin = cylinder('Reflecting pool bottom', (0, .8, .12), 1.16, .24, blue)
    ring('Pool surround', basin.location + Vector((0, 0, .14)), 1.13, .083, slate)
    ring('Mirrored sculpture', (0, .77, 1.05), .68, .13, silver, (1.36, .45, .1))
    ball = sphere('Sliding silver ball', (-.88, -.68, .33), .31, silver)
    screen = box('Near slate screen', (.45 + rng.random() * .22, -.78, .57), (.24, .21, 1.14), warm, .06)
    camera(s, (2.55, -6.4, 2.28), (0, .54, 1.17), 51)
    key = area('Animated amber lantern', (-2.2, 0, 2.2), (0, .85, .3), (1, .52, .22), 340, 1.15)
    area('Blue lantern', (2.22, .11, 2.4), (0, .7, .3), (.28, .55, 1), 405, 1.3)
    area('Overhead reflected skylight', (0, 2.2, 4), (0, .7, .6), (.55, .72, 1), 280, 2.55)
    return [ball, screen], key


NEW = {'greenhouse': greenhouse, 'industrial_aisle': industrial, 'kinetic_mobiles': mobiles,
       'outdoor_arcade': arcade, 'night_courtyard': courtyard}


def build(scene, spec):
    family, variant = spec['family'], spec['variant']
    if spec['pilot']:
        BUILDERS[family](scene)
        return
    rng = random.Random(spec['scene_seed'])
    if family in NEW:
        movers, key = NEW[family](scene, rng)
    else:
        BUILDERS[family](scene)
        movers = [o for o in scene.objects if o.type == 'MESH' and o.animation_data]
        if not movers:
            movers = [scene.objects['Reflecting brass globe']]
        key = next(o for o in scene.objects if o.type == 'LIGHT')
        for obj in scene.objects:
            if obj.animation_data:
                obj.animation_data_clear()
            if obj.type == 'LIGHT' and obj.data.animation_data:
                obj.data.animation_data_clear()
        for mat in bpy.data.materials:
            old = mat.diffuse_color
            color = tuple(min(.92, value * rng.uniform(.77, 1.32)) for value in old[:3])
            mat.diffuse_color = (*color, 1)
            if mat.use_nodes and 'Principled BSDF' in mat.node_tree.nodes:
                mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = mat.diffuse_color
    cam = scene.camera
    cam.data.lens *= rng.uniform(.88, 1.07)
    cam.location.x += rng.uniform(-.30, .30)
    gaze = cam.location + cam.rotation_euler.to_matrix() @ Vector((0, 0, -6))
    if variant in (1, 2, 5):
        original = cam.location.copy()
        delta = rng.uniform(.75, 1.42) * (-1 if variant == 2 else 1)
        if family == 'industrial_aisle':
            delta *= .36
        for frame, shift in ((0, -delta / 2), (25, delta / 2)):
            cam.location = original + Vector((shift, .20 * shift, .06 * shift))
            aim(cam, gaze + Vector((shift * .31, 0, 0)))
            cam.keyframe_insert('location', frame=frame)
            cam.keyframe_insert('rotation_euler', frame=frame)
    if variant in (1, 5):
        for i, obj in enumerate(movers):
            base, rot = obj.location.copy(), obj.rotation_euler.copy()
            magnitude = .18 if family in ('greenhouse', 'kinetic_mobiles') else (.72 if len(movers) < 3 else .28)
            dx = magnitude * (-1 if i % 2 else 1)
            animate(obj, 'location', [(0, base + Vector((-dx, 0, 0))), (25, base + Vector((dx, .13, .08)))])
            if family in ('mechanism', 'greenhouse', 'kinetic_mobiles'):
                angle = .58 if family == 'mechanism' else .23
                animate(obj, 'rotation_euler', [(0, rot), (25, (rot.x + angle, rot.y - angle, rot.z + angle))])
    if variant in (3, 5):
        power = key.data.energy
        animate(key.data, 'energy', [(0, power * .44), (11, power * 1.63), (25, power * .72)])
