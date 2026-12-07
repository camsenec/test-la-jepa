"""Small CPU ray-cast renderer for vertex-coloured meshes (Open3D RaycastingScene), used by the
Polycam tools to draw meshes from photo poses or from overview cameras."""

import cv2
import numpy as np
import open3d as o3d


def make_scene(m):
    m = o3d.geometry.TriangleMesh(m)
    m.compute_triangle_normals()
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    return sc, np.asarray(m.triangles), np.asarray(m.vertex_colors), np.asarray(m.triangle_normals)


def culled(m, eye):
    """Copy of m without the triangles that face away from eye (see through the near walls)."""
    mm = o3d.geometry.TriangleMesh(m)
    mm.compute_triangle_normals()
    tri = np.asarray(mm.triangles)
    cen = np.asarray(mm.vertices)[tri].mean(1)
    mm.remove_triangles_by_mask(((np.asarray(eye) - cen) * np.asarray(mm.triangle_normals)).sum(1) < 0)
    return mm


def render(scene, K, T_c2w_cv, w, h, shade=False, bg=None):
    sc, tris, cols, tn = scene
    rays = sc.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(np.linalg.inv(T_c2w_cv)), w, h)
    r = sc.cast_rays(rays)
    pid = r["primitive_ids"].numpy()
    hit = pid != o3d.t.geometry.RaycastingScene.INVALID_ID
    uv = r["primitive_uvs"].numpy()
    img = np.zeros((h, w, 3), np.float32)
    t = tris[pid[hit]]
    u, v = uv[hit][:, :1], uv[hit][:, 1:]
    img[hit] = cols[t[:, 0]] * (1 - u - v) + cols[t[:, 1]] * u + cols[t[:, 2]] * v
    if shade:
        d = rays.numpy()[..., 3:][hit]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        img[hit] *= 0.55 + 0.45 * np.abs((tn[pid[hit]] * d).sum(1, keepdims=True))
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if bg is not None:
        img[~hit] = bg
    return img, hit


def look_at(eye, target, upv=(0, 0, 1.0)):
    """camera-to-world, OpenCV camera (+x right, +y down, +z forward)."""
    eye, target, upv = (np.asarray(a, float) for a in (eye, target, upv))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, upv)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
    T[:3, 3] = eye
    return T


def upright(img, T_c2w_gl, up_world=(0, 1.0, 0)):
    """Rotate a sensor-oriented image so that world up points up (T in the OpenGL camera convention)."""
    up_cam = T_c2w_gl[:3, :3].T @ np.asarray(up_world)
    k = int(np.round(np.arctan2(-up_cam[0], up_cam[1]) / (np.pi / 2))) % 4
    return np.ascontiguousarray(np.rot90(img, -k)) if k else img


def label(img, text, org=(10, 30), scale=0.8):
    img = img.copy()
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img
