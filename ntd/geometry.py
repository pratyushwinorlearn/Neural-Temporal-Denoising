"""Pixel-center, first-surface features for opaque rigid geometry."""

import bpy
import numpy as np
from mathutils import Vector


def camera_matrices(scene, graph, width, height):
    camera = scene.camera.evaluated_get(graph)
    world = camera.matrix_world.copy()
    projection = camera.calc_matrix_camera(graph, x=width, y=height)
    return world, projection


def cast(scene, graph, origin, direction, clip_length):
    return scene.ray_cast(graph, origin, direction, distance=clip_length)


def raster(scene, frame, width, height):
    scene.frame_set(frame)
    graph = bpy.context.evaluated_depsgraph_get()
    world, projection = camera_matrices(scene, graph, width, height)
    view = world.inverted()
    unproject = (projection @ view).inverted()
    camera_origin = world.translation
    forward = world.to_3x3() @ Vector((0, 0, -1))
    ortho = scene.camera.data.type == 'ORTHO'
    clip = scene.camera.data.clip_end - scene.camera.data.clip_start
    current = {}
    for obj in scene.objects:
        if obj.type == 'MESH':
            transform = obj.evaluated_get(graph).matrix_world.copy()
            current[obj.pass_index] = (
                obj.name, transform, transform.inverted(),
                tuple(obj.data.materials[0].diffuse_color[:3]),
            )
    depth = np.zeros((height, width), np.float32)
    normal = np.zeros((height, width, 3), np.float16)
    albedo = np.zeros_like(normal)
    index = np.zeros((height, width), np.uint16)
    local = np.zeros((height, width, 3), np.float32)
    for y in range(height):
        ndc_y = 1 - (2 * y + 1) / height
        for x in range(width):
            near = unproject @ Vector(((2 * x + 1) / width - 1, ndc_y, -1, 1))
            origin = near.to_3d() / near.w
            direction = forward if ortho else (origin - camera_origin).normalized()
            distance = clip if ortho else clip / direction.dot(forward)
            hit, point, n, _, obj, _ = cast(scene, graph, origin, direction, distance)
            if hit:
                obj_id = obj.pass_index
                _, _, inverse, color = current[obj_id]
                index[y, x] = obj_id
                depth[y, x] = -(view @ point).z
                normal[y, x] = n
                albedo[y, x] = color
                local[y, x] = inverse @ point

    flow = np.zeros((height, width, 2), np.float32)
    previous_depth = np.zeros_like(depth)
    in_bounds = np.zeros((height, width), bool)
    visible = np.zeros_like(in_bounds)
    if frame > scene.frame_start:
        scene.frame_set(frame - 1)
        graph = bpy.context.evaluated_depsgraph_get()
        prev_world, prev_projection = camera_matrices(scene, graph, width, height)
        prev_view = prev_world.inverted()
        to_clip = np.asarray(prev_projection @ prev_view, dtype=np.float64)
        same_camera = (np.array_equal(world, prev_world) and np.array_equal(projection, prev_projection))
        camera_origin = prev_world.translation
        forward = prev_world.to_3x3() @ Vector((0, 0, -1))
        for obj_id in np.unique(index[index != 0]):
            name, transform, _, _ = current[obj_id]
            matrix = scene.objects[name].evaluated_get(graph).matrix_world
            y, x = np.nonzero(index == obj_id)
            obj_space = local[y, x]
            matrix = np.asarray(matrix, dtype=np.float64)
            points = obj_space @ matrix[:3, :3].T + matrix[:3, 3]
            projected = points @ to_clip[:, :3].T + to_clip[:, 3]
            projectable = projected[:, 3] > 1e-6
            projected[projectable, :3] /= projected[projectable, 3, None]
            if same_camera and np.array_equal(matrix, transform):
                # Identity projection uses the original pixel center without a float32 ray round trip.
                u, v = x, y
            else:
                u = (projected[:, 0] + 1) * width / 2 - .5
                v = (1 - projected[:, 1]) * height / 2 - .5
            flow[y[projectable], x[projectable]] = np.stack((u - x, v - y), axis=1)[projectable]
            view_row = np.asarray(prev_view[2])
            previous_depth[y[projectable], x[projectable]] = -(points @ view_row[:3] + view_row[3])[projectable]
            indices = np.flatnonzero(projectable & (u >= -.5) & (u < width - .5)
                                     & (v >= -.5) & (v < height - .5) & (abs(projected[:, 2]) <= 1))
            in_bounds[y[indices], x[indices]] = True
            for i in indices:
                point = Vector(points[i])
                if ortho:
                    direction = forward
                    origin = point - forward * ((point - camera_origin).dot(forward) - scene.camera.data.clip_start)
                else:
                    direction = (point - camera_origin).normalized()
                    origin = camera_origin + direction * (scene.camera.data.clip_start / direction.dot(forward))
                distance = (point - origin).length
                # Allow float32 world-coordinate error when comparing the two ray hits.
                tolerance = max(.0005, distance * .0001)
                hit, first, _, _, obj, _ = cast(scene, graph, origin, direction, distance + tolerance)
                visible[y[i], x[i]] = (hit and obj.pass_index == obj_id
                                        and (first - point).length <= tolerance)
        scene.frame_set(frame)
    return {
        'depth': depth, 'normal': normal, 'albedo': albedo, 'object_id': index,
        'valid': index != 0, 'backward_flow': flow, 'previous_depth': previous_depth,
        'history_in_bounds': in_bounds, 'history_visible': visible,
    }, {'camera_to_world': [list(row) for row in world], 'projection': [list(row) for row in projection]}
