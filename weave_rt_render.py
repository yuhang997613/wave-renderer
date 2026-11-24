#!/usr/bin/env python3
# Weave RT Render v1.0 — 3D 光线追踪与路径追踪渲染引擎
# 核心: Vec3/几何基元 + BVH 加速 + Whitted 光线追踪 + Monte Carlo 路径追踪
# 深度性能对比: 2D 光栅化 vs 3D 光线追踪 vs 路径追踪 vs 混合管线

import sys, math, json, time, random
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
from collections import OrderedDict
from enum import Enum

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from weave_render import Weave_render, RenderConfig, RenderStats, COLOR_SPACES, RENDER_PASSES


class RayMode(Enum):
    WHITTED = "whitted"
    PATH_TRACE = "path_trace"
    HYBRID = "hybrid"
    AMBIENT_OCCLUSION = "ao"
    SHADOW_MAP = "shadow_map"


class RTQuality(Enum):
    DRAFT = (1, 4, 2)
    LOW = (4, 8, 4)
    MEDIUM = (16, 16, 8)
    HIGH = (64, 32, 16)
    ULTRA = (256, 64, 32)
    CINEMATIC = (1024, 128, 64)

    def __init__(self, spp: int, max_depth: int, shadow_rays: int):
        self.spp = spp
        self.max_depth = max_depth
        self.shadow_rays = shadow_rays


@dataclass
class Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __add__(self, o):
        return Vec3(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o):
        return Vec3(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, s):
        if isinstance(s, Vec3):
            return Vec3(self.x * s.x, self.y * s.y, self.z * s.z)
        return Vec3(self.x * s, self.y * s, self.z * s)

    def __truediv__(self, s):
        return Vec3(self.x / s, self.y / s, self.z / s)

    def __neg__(self):
        return Vec3(-self.x, -self.y, -self.z)

    def dot(self, o):
        return self.x * o.x + self.y * o.y + self.z * o.z

    def cross(self, o):
        return Vec3(self.y * o.z - self.z * o.y,
                    self.z * o.x - self.x * o.z,
                    self.x * o.y - self.y * o.x)

    def length(self):
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def length_sq(self):
        return self.x * self.x + self.y * self.y + self.z * self.z

    def normalize(self):
        l = self.length()
        if l < 1e-20:
            return Vec3(0, 0, 0)
        return Vec3(self.x / l, self.y / l, self.z / l)

    def reflect(self, normal: 'Vec3'):
        d = self.dot(normal)
        return self - normal * (2.0 * d)

    def refract(self, normal: 'Vec3', ior_ratio: float):
        cos_i = max(-1.0, min(1.0, self.dot(normal)))
        sin_t2 = ior_ratio * ior_ratio * (1.0 - cos_i * cos_i)
        if sin_t2 > 1.0:
            return None
        cos_t = math.sqrt(1.0 - sin_t2)
        return self * ior_ratio + normal * (ior_ratio * cos_i - cos_t)

    def lerp(self, o, t: float):
        return Vec3(self.x + (o.x - self.x) * t,
                    self.y + (o.y - self.y) * t,
                    self.z + (o.z - self.z) * t)

    def to_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def to_list(self) -> List[float]:
        return [self.x, self.y, self.z]

    def clamp(self, mi=0.0, ma=1.0):
        return Vec3(max(mi, min(ma, self.x)),
                    max(mi, min(ma, self.y)),
                    max(mi, min(ma, self.z)))

    def to_color_255(self) -> Tuple[int, int, int]:
        c = self.clamp(0.0, 1.0)
        gamma = 1.0 / 2.2
        return (int(c.x ** gamma * 255.99),
                int(c.y ** gamma * 255.99),
                int(c.z ** gamma * 255.99))

    def to_psi(self) -> float:
        c = self.clamp(0.0, 1.0)
        return (c.x + c.y + c.z) / 3.0

    @staticmethod
    def random_in_unit_sphere():
        while True:
            v = Vec3(random.random() * 2 - 1, random.random() * 2 - 1, random.random() * 2 - 1)
            if v.length_sq() < 1.0:
                return v

    @staticmethod
    def random_unit_vector():
        return Vec3.random_in_unit_sphere().normalize()

    @staticmethod
    def random_on_hemisphere(normal: 'Vec3'):
        on_unit = Vec3.random_unit_vector()
        if on_unit.dot(normal) > 0.0:
            return on_unit
        return -on_unit

    @staticmethod
    def random_in_unit_disk():
        while True:
            v = Vec3(random.random() * 2 - 1, random.random() * 2 - 1, 0)
            if v.length_sq() < 1.0:
                return v

    @staticmethod
    def from_array(arr):
        return Vec3(arr[0], arr[1], arr[2] if len(arr) > 2 else 0.0)


@dataclass
class Ray:
    origin: Vec3
    direction: Vec3
    time: float = 0.0

    def at(self, t: float):
        return self.origin + self.direction * t


@dataclass
class AABB:
    min: Vec3
    max: Vec3

    def hit(self, ray: Ray, t_min: float, t_max: float) -> bool:
        ox, oy, oz = ray.origin.x, ray.origin.y, ray.origin.z
        dx, dy, dz = ray.direction.x, ray.direction.y, ray.direction.z
        mx, my, mz = self.min.x, self.min.y, self.min.z
        Mx, My, Mz = self.max.x, self.max.y, self.max.z
        for inv_d, o, mi, ma in [(1.0 / (dx or 1e-30), ox, mx, Mx),
                                  (1.0 / (dy or 1e-30), oy, my, My),
                                  (1.0 / (dz or 1e-30), oz, mz, Mz)]:
            t0 = (mi - o) * inv_d
            t1 = (ma - o) * inv_d
            if inv_d < 0.0:
                t0, t1 = t1, t0
            t_min = max(t0, t_min)
            t_max = min(t1, t_max)
            if t_max <= t_min:
                return False
        return True

    def surface_area(self) -> float:
        d = self.max - self.min
        return 2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)

    @staticmethod
    def surrounding(box0: 'AABB', box1: 'AABB') -> 'AABB':
        small = Vec3(min(box0.min.x, box1.min.x),
                     min(box0.min.y, box1.min.y),
                     min(box0.min.z, box1.min.z))
        big = Vec3(max(box0.max.x, box1.max.x),
                   max(box0.max.y, box1.max.y),
                   max(box0.max.z, box1.max.z))
        return AABB(small, big)

    @staticmethod
    def empty():
        return AABB(Vec3(float('inf'), float('inf'), float('inf')),
                    Vec3(float('-inf'), float('-inf'), float('-inf')))


@dataclass
class HitRecord:
    t: float = float('inf')
    point: Vec3 = field(default_factory=Vec3)
    normal: Vec3 = field(default_factory=Vec3)
    material: Optional['Material'] = None
    front_face: bool = True
    u: float = 0.0
    v: float = 0.0
    object_id: int = -1

    def set_face_normal(self, ray: Ray, outward_normal: Vec3):
        self.front_face = ray.direction.dot(outward_normal) < 0
        self.normal = outward_normal if self.front_face else -outward_normal


@dataclass
class Material:
    name: str = "default"
    albedo: Vec3 = field(default_factory=lambda: Vec3(0.8, 0.8, 0.8))
    metallic: float = 0.0
    roughness: float = 0.5
    emission: Vec3 = field(default_factory=Vec3)
    emission_strength: float = 0.0
    ior: float = 1.5
    transparency: float = 0.0
    specular: float = 0.5
    specular_tint: Vec3 = field(default_factory=lambda: Vec3(1, 1, 1))
    subsurface: float = 0.0
    anisotropic: float = 0.0
    sheen: float = 0.0
    sheen_tint: Vec3 = field(default_factory=lambda: Vec3(1, 1, 1))
    clearcoat: float = 0.0
    clearcoat_roughness: float = 0.03

    def schlick(self, cosine: float) -> float:
        r0 = (1.0 - self.ior) / (1.0 + self.ior)
        r0 = r0 * r0
        return r0 + (1.0 - r0) * (1.0 - cosine) ** 5

    def scatter_direction(self, ray_dir: Vec3, normal: Vec3) -> Vec3:
        diffuse = (normal + Vec3.random_unit_vector()).normalize()
        specular = ray_dir.reflect(normal)
        if random.random() < self.metallic:
            scattered = specular + Vec3.random_in_unit_sphere() * self.roughness
        else:
            scattered = diffuse.lerp(specular, self.specular * (1.0 - self.metallic))
        scattered = scattered.normalize()
        if scattered.dot(normal) < 0.001:
            scattered = normal
        return scattered

    def to_dict(self) -> Dict:
        return {
            'name': self.name,
            'albedo': self.albedo.to_list(),
            'metallic': self.metallic,
            'roughness': self.roughness,
            'emission': self.emission.to_list(),
            'emission_strength': self.emission_strength,
            'ior': self.ior,
            'transparency': self.transparency,
            'specular': self.specular,
            'subsurface': self.subsurface,
            'anisotropic': self.anisotropic,
            'clearcoat': self.clearcoat,
        }

    @staticmethod
    def create(name: str, albedo: Vec3, metallic=0.0, roughness=0.5,
               emission=None, emission_strength=0.0, ior=1.5,
               transparency=0.0, specular=0.5):
        return Material(name=name, albedo=albedo, metallic=metallic,
                        roughness=roughness, emission=emission or Vec3(),
                        emission_strength=emission_strength, ior=ior,
                        transparency=transparency, specular=specular)

    @staticmethod
    def metal(name: str, color: Vec3, roughness: float = 0.1):
        return Material(name=name, albedo=color, metallic=1.0, roughness=roughness)

    @staticmethod
    def glass(name: str, color: Vec3 = None, ior: float = 1.5):
        c = color or Vec3(1, 1, 1)
        return Material(name=name, albedo=c, metallic=0.0, roughness=0.0,
                        transparency=1.0, ior=ior, specular=1.0)

    @staticmethod
    def light(name: str, color: Vec3, strength: float = 5.0):
        return Material(name=name, albedo=color, emission=color, emission_strength=strength)

    @staticmethod
    def diffuse(name: str, color: Vec3):
        return Material(name=name, albedo=color, metallic=0.0, roughness=1.0)


class GeometryType(Enum):
    SPHERE = "sphere"
    TRIANGLE = "triangle"
    MESH = "mesh"
    PLANE = "plane"
    DISK = "disk"
    CYLINDER = "cylinder"


class Hittable:
    def __init__(self, geo_type: GeometryType, material: Material = None,
                 object_id: int = -1, name: str = ""):
        self.geo_type = geo_type
        self.material = material or Material()
        self.object_id = object_id
        self.name = name or f"{geo_type.value}_{object_id}"
        self.center = Vec3()
        self.radius = 0.0
        self.v0 = self.v1 = self.v2 = Vec3()
        self.normal_geom = Vec3()
        self._bbox = None
        self._triangles: List['Hittable'] = []

    def hit(self, ray: Ray, t_min: float, t_max: float) -> Optional[HitRecord]:
        if self.geo_type == GeometryType.SPHERE:
            return self._hit_sphere(ray, t_min, t_max)
        elif self.geo_type == GeometryType.TRIANGLE:
            return self._hit_triangle(ray, t_min, t_max)
        elif self.geo_type == GeometryType.MESH:
            return self._hit_mesh(ray, t_min, t_max)
        elif self.geo_type == GeometryType.DISK:
            return self._hit_disk(ray, t_min, t_max)
        return None

    def _hit_sphere(self, ray: Ray, t_min: float, t_max: float) -> Optional[HitRecord]:
        oc = ray.origin - self.center
        a = ray.direction.length_sq()
        half_b = oc.dot(ray.direction)
        c = oc.length_sq() - self.radius * self.radius
        disc = half_b * half_b - a * c
        if disc < 0:
            return None
        sqrtd = math.sqrt(disc)
        root = (-half_b - sqrtd) / a
        if root < t_min or root > t_max:
            root = (-half_b + sqrtd) / a
            if root < t_min or root > t_max:
                return None
        rec = HitRecord()
        rec.t = root
        rec.point = ray.at(root)
        outward_normal = (rec.point - self.center) / self.radius
        rec.set_face_normal(ray, outward_normal)
        rec.material = self.material
        rec.object_id = self.object_id
        theta = math.acos(max(-1.0, min(1.0, -rec.point.y / max(self.radius, 0.001))))
        phi = math.atan2(-rec.point.z, rec.point.x) + math.pi
        rec.u = phi / (2 * math.pi)
        rec.v = theta / math.pi
        return rec

    def _hit_triangle(self, ray: Ray, t_min: float, t_max: float) -> Optional[HitRecord]:
        e1 = self.v1 - self.v0
        e2 = self.v2 - self.v0
        pvec = ray.direction.cross(e2)
        det = e1.dot(pvec)
        if abs(det) < 1e-12:
            return None
        inv_det = 1.0 / det
        tvec = ray.origin - self.v0
        u = tvec.dot(pvec) * inv_det
        if u < 0.0 or u > 1.0:
            return None
        qvec = tvec.cross(e1)
        v = ray.direction.dot(qvec) * inv_det
        if v < 0.0 or u + v > 1.0:
            return None
        t = e2.dot(qvec) * inv_det
        if t < t_min or t > t_max:
            return None
        rec = HitRecord()
        rec.t = t
        rec.point = ray.at(t)
        outward_normal = e1.cross(e2).normalize()
        rec.set_face_normal(ray, outward_normal)
        rec.material = self.material
        rec.object_id = self.object_id
        rec.u, rec.v = u, v
        return rec

    def _hit_mesh(self, ray: Ray, t_min: float, t_max: float) -> Optional[HitRecord]:
        closest = None
        closest_t = t_max
        for tri in self._triangles:
            hit = tri._hit_triangle(ray, t_min, closest_t)
            if hit is not None:
                closest_t = hit.t
                closest = hit
        return closest

    def _hit_disk(self, ray: Ray, t_min: float, t_max: float) -> Optional[HitRecord]:
        denom = ray.direction.dot(self.normal_geom)
        if abs(denom) < 1e-12:
            return None
        t = (self.center - ray.origin).dot(self.normal_geom) / denom
        if t < t_min or t > t_max:
            return None
        p = ray.at(t)
        if (p - self.center).length_sq() > self.radius * self.radius:
            return None
        rec = HitRecord()
        rec.t = t
        rec.point = p
        outward_normal = self.normal_geom
        rec.set_face_normal(ray, outward_normal)
        rec.material = self.material
        rec.object_id = self.object_id
        return rec

    def bbox(self) -> AABB:
        if self._bbox is not None:
            return self._bbox
        if self.geo_type == GeometryType.SPHERE:
            r = Vec3(self.radius, self.radius, self.radius)
            self._bbox = AABB(self.center - r, self.center + r)
        elif self.geo_type in (GeometryType.TRIANGLE, GeometryType.MESH):
            pts = [self.v0, self.v1, self.v2]
            mi = Vec3(min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))
            ma = Vec3(max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))
            self._bbox = AABB(mi, ma)
        else:
            self._bbox = AABB(Vec3(-1, -1, -1), Vec3(1, 1, 1))
        return self._bbox

    @staticmethod
    def make_sphere(center: Vec3, radius: float, material: Material,
                    obj_id: int = -1, name: str = ""):
        h = Hittable(GeometryType.SPHERE, material, obj_id, name)
        h.center = center
        h.radius = radius
        return h

    @staticmethod
    def make_triangle(v0: Vec3, v1: Vec3, v2: Vec3, material: Material,
                      obj_id: int = -1, name: str = ""):
        h = Hittable(GeometryType.TRIANGLE, material, obj_id, name)
        h.v0, h.v1, h.v2 = v0, v1, v2
        return h

    @staticmethod
    def make_mesh(triangles: List['Hittable'], material: Material = None,
                  obj_id: int = -1, name: str = ""):
        h = Hittable(GeometryType.MESH, material or Material(), obj_id, name)
        h._triangles = triangles
        return h

    @staticmethod
    def make_disk(center: Vec3, normal: Vec3, radius: float, material: Material,
                  obj_id: int = -1, name: str = ""):
        h = Hittable(GeometryType.DISK, material, obj_id, name)
        h.center = center
        h.normal_geom = normal.normalize()
        h.radius = radius
        return h


class BVHNode:
    def __init__(self, objects: List[Hittable], start: int = 0, end: int = -1,
                 time0: float = 0.0, time1: float = 0.0, max_depth: int = 0):
        self.left = None
        self.right = None
        self.bbox = AABB.empty()
        self.object: Optional[Hittable] = None
        self.max_depth = max_depth
        if end < 0:
            end = len(objects)
        self._build(objects, start, end, 0)

    def _build(self, objects: List[Hittable], start: int, end: int, depth: int):
        n = end - start
        if n == 1:
            self.object = objects[start]
            self.bbox = self.object.bbox()
            return
        if n == 2:
            self.left = BVHNode(objects, start, start + 1, max_depth=depth + 1)
            self.right = BVHNode(objects, start + 1, end, max_depth=depth + 1)
            self.bbox = AABB.surrounding(self.left.bbox, self.right.bbox)
            return
        centroid_bbox = AABB.empty()
        for i in range(start, end):
            b = objects[i].bbox()
            centroid_bbox = AABB.surrounding(centroid_bbox,
                                             AABB(b.min, b.max))
        axis = 0
        d = centroid_bbox.max - centroid_bbox.min
        if d.y > d.x:
            axis = 1
        if d.z > d.to_tuple()[axis]:
            axis = 2
        mid = (start + end) // 2
        sorted_objs = sorted(objects[start:end],
                             key=lambda o: o.bbox().min.to_tuple()[axis] +
                                           o.bbox().max.to_tuple()[axis])
        objects[start:end] = sorted_objs
        self.left = BVHNode(objects, start, mid, max_depth=depth + 1)
        self.right = BVHNode(objects, mid, end, max_depth=depth + 1)
        self.bbox = AABB.surrounding(self.left.bbox, self.right.bbox)

    def hit(self, ray: Ray, t_min: float, t_max: float) -> Optional[HitRecord]:
        if not self.bbox.hit(ray, t_min, t_max):
            return None
        if self.object is not None:
            return self.object.hit(ray, t_min, t_max)
        hit_left = self.left.hit(ray, t_min, t_max) if self.left else None
        if hit_left:
            t_max = hit_left.t
        hit_right = self.right.hit(ray, t_min, t_max) if self.right else None
        return hit_right if hit_right else hit_left

    def stats(self) -> Dict:
        total, leaf = self._count_nodes()
        return {
            'total_nodes': total,
            'leaf_nodes': leaf,
            'inner_nodes': total - leaf,
            'max_depth': self._max_depth(),
        }

    def _count_nodes(self) -> Tuple[int, int]:
        if self.object is not None:
            return 1, 1
        tl, ll = self.left._count_nodes() if self.left else (0, 0)
        tr, lr = self.right._count_nodes() if self.right else (0, 0)
        return 1 + tl + tr, ll + lr

    def _max_depth(self) -> int:
        if self.object is not None:
            return self.max_depth
        ld = self.left._max_depth() if self.left else 0
        rd = self.right._max_depth() if self.right else 0
        return max(ld, rd)


@dataclass
class Camera:
    origin: Vec3 = field(default_factory=lambda: Vec3(0, 0, -5))
    look_at: Vec3 = field(default_factory=lambda: Vec3(0, 0, 0))
    up: Vec3 = field(default_factory=lambda: Vec3(0, 1, 0))
    fov: float = 40.0
    aperture: float = 0.0
    focus_dist: float = 10.0
    W: int = 1920
    H: int = 1080

    def __post_init__(self):
        self.update()

    def update(self):
        theta = math.radians(self.fov)
        h = math.tan(theta / 2.0)
        viewport_h = 2.0 * h
        viewport_w = viewport_h * (self.W / self.H)
        self.w = (self.origin - self.look_at).normalize()
        self.u = self.up.cross(self.w).normalize()
        self.v = self.w.cross(self.u)
        self.horizontal = self.u * viewport_w * self.focus_dist
        self.vertical = self.v * viewport_h * self.focus_dist
        self.lower_left = self.origin - self.horizontal / 2.0 - self.vertical / 2.0 - self.w * self.focus_dist
        self.lens_radius = self.aperture / 2.0

    def get_ray(self, s: float, t: float) -> Ray:
        rd = Vec3.random_in_unit_disk() * self.lens_radius
        offset = self.u * rd.x + self.v * rd.y
        direction = self.lower_left + self.horizontal * s + self.vertical * t - self.origin - offset
        return Ray(self.origin + offset, direction.normalize())

    def set_resolution(self, w: int, h: int):
        self.W = w
        self.H = h
        self.update()

    def orbit(self, angle_deg: float):
        rad = math.radians(angle_deg)
        dir_vec = self.origin - self.look_at
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        new_x = cos_a * dir_vec.x - sin_a * dir_vec.z
        new_z = sin_a * dir_vec.x + cos_a * dir_vec.z
        self.origin = Vec3(new_x, dir_vec.y, new_z) + self.look_at
        self.update()

    def dolly(self, distance: float):
        dir_vec = (self.look_at - self.origin).normalize()
        self.origin = self.origin + dir_vec * distance
        self.update()

    def to_dict(self) -> Dict:
        return {
            'origin': self.origin.to_list(),
            'look_at': self.look_at.to_list(),
            'fov': self.fov,
            'aperture': self.aperture,
            'focus_dist': self.focus_dist,
            'resolution': f'{self.W}x{self.H}',
        }


class Scene:
    def __init__(self, name: str = "default"):
        self.name = name
        self.objects: List[Hittable] = []
        self.lights: List[Hittable] = []
        self.camera = Camera()
        self.bg_color = Vec3(0.05, 0.05, 0.08)
        self.ambient = Vec3(0.02, 0.02, 0.03)
        self._bvh: Optional[BVHNode] = None
        self._next_id = 0

    def _next_obj_id(self) -> int:
        self._next_id += 1
        return self._next_id - 1

    def add_object(self, obj: Hittable):
        if obj.object_id < 0:
            obj.object_id = self._next_obj_id()
        self.objects.append(obj)
        if obj.material and obj.material.emission_strength > 0:
            self.lights.append(obj)
        self._bvh = None

    def add_sphere(self, center: Vec3, radius: float, material: Material,
                   name: str = ""):
        s = Hittable.make_sphere(center, radius, material, self._next_obj_id(), name)
        self.objects.append(s)
        if material.emission_strength > 0:
            self.lights.append(s)
        self._bvh = None
        return s

    def add_triangle(self, v0: Vec3, v1: Vec3, v2: Vec3, material: Material):
        t = Hittable.make_triangle(v0, v1, v2, material, self._next_obj_id())
        self.objects.append(t)
        if material.emission_strength > 0:
            self.lights.append(t)
        self._bvh = None
        return t

    def add_quad(self, v0: Vec3, v1: Vec3, v2: Vec3, v3: Vec3, material: Material):
        t1 = self.add_triangle(v0, v1, v2, material)
        t2 = self.add_triangle(v0, v2, v3, material)
        return [t1, t2]

    def build_bvh(self):
        if not self.objects:
            self._bvh = None
            return
        self._bvh = BVHNode(self.objects)

    def hit(self, ray: Ray, t_min: float = 0.001, t_max: float = float('inf')) -> Optional[HitRecord]:
        if self._bvh is None:
            self.build_bvh()
        if self._bvh is None:
            closest = None
            closest_t = t_max
            for obj in self.objects:
                hit = obj.hit(ray, t_min, closest_t)
                if hit is not None:
                    closest_t = hit.t
                    closest = hit
            return closest
        return self._bvh.hit(ray, t_min, t_max)

    def stats(self) -> Dict:
        return {
            'name': self.name,
            'objects': len(self.objects),
            'lights': len(self.lights),
            'triangles': sum(len(o._triangles) for o in self.objects
                             if o.geo_type == GeometryType.MESH),
            'camera': self.camera.to_dict(),
            'bvh': self._bvh.stats() if self._bvh else {'total_nodes': 0},
        }

    @staticmethod
    def cornell_box() -> 'Scene':
        s = Scene("cornell_box")
        red = Material.diffuse("red", Vec3(0.65, 0.05, 0.05))
        white = Material.diffuse("white", Vec3(0.73, 0.73, 0.73))
        green = Material.diffuse("green", Vec3(0.12, 0.45, 0.15))
        light_mat = Material.light("light", Vec3(1, 1, 1), 15.0)
        metal = Material.metal("metal", Vec3(0.9, 0.6, 0.3), 0.1)
        glass = Material.glass("glass", Vec3(1, 1, 1), 1.5)

        s.add_quad(Vec3(-1, -1, -1), Vec3(-1, -1, 1), Vec3(-1, 1, 1), Vec3(-1, 1, -1), green)
        s.add_quad(Vec3(1, -1, 1), Vec3(1, -1, -1), Vec3(1, 1, -1), Vec3(1, 1, 1), red)
        s.add_quad(Vec3(-1, -1, 1), Vec3(1, -1, 1), Vec3(1, -1, -1), Vec3(-1, -1, -1), white)
        s.add_quad(Vec3(-1, 1, -1), Vec3(1, 1, -1), Vec3(1, 1, 1), Vec3(-1, 1, 1), white)
        s.add_quad(Vec3(-1, -1, -1), Vec3(1, -1, -1), Vec3(1, 1, -1), Vec3(-1, 1, -1), white)

        s.add_quad(Vec3(-0.3, 0.99, 0.2), Vec3(0.3, 0.99, 0.2),
                   Vec3(0.3, 0.99, -0.2), Vec3(-0.3, 0.99, -0.2), light_mat)

        s.add_sphere(Vec3(0.4, -0.7, -0.3), 0.3, metal, "metal_sphere")
        s.add_sphere(Vec3(-0.35, -0.55, 0.35), 0.45, glass, "glass_sphere")

        s.camera.origin = Vec3(0, 0, -4.5)
        s.camera.look_at = Vec3(0, -0.3, 0)
        s.camera.fov = 40
        s.camera.update()
        s.build_bvh()
        return s

    @staticmethod
    def three_spheres() -> 'Scene':
        s = Scene("three_spheres")
        ground = Material.diffuse("ground", Vec3(0.5, 0.5, 0.5))
        center = Material.diffuse("center", Vec3(0.1, 0.2, 0.8))
        left = Material.metal("left", Vec3(0.8, 0.6, 0.2), 0.3)
        right = Material.glass("right", Vec3(0.8, 0.8, 0.8), 1.5)

        s.add_sphere(Vec3(0, -100.5, -1), 100.0, ground, "ground")
        s.add_sphere(Vec3(0, 0, -1), 0.5, center, "center")
        s.add_sphere(Vec3(-1, 0, -1), 0.5, left, "left")
        s.add_sphere(Vec3(1, 0, -1), 0.5, right, "right")

        s.camera.origin = Vec3(0, 0, -3)
        s.camera.look_at = Vec3(0, 0, -1)
        s.camera.fov = 45
        s.camera.update()
        s.build_bvh()
        return s

    @staticmethod
    def complex_scene() -> 'Scene':
        s = Scene("complex")
        colors = [Vec3(0.9, 0.2, 0.2), Vec3(0.2, 0.9, 0.2), Vec3(0.2, 0.2, 0.9),
                  Vec3(0.9, 0.9, 0.2), Vec3(0.9, 0.2, 0.9), Vec3(0.2, 0.9, 0.9),
                  Vec3(0.7, 0.5, 0.3), Vec3(0.3, 0.7, 0.5)]
        ground = Material.diffuse("ground", Vec3(0.4, 0.4, 0.4))
        s.add_sphere(Vec3(0, -100.5, -1), 100.0, ground, "ground")

        mats = [Material.metal(f"m{i}", c, random.random() * 0.5) if i % 3 == 0
                else Material.diffuse(f"d{i}", c) for i, c in enumerate(colors)]

        for i in range(20):
            x = (random.random() - 0.5) * 6
            y = random.random() * 2 - 0.8
            z = random.random() * 3 - 3.5
            r = 0.1 + random.random() * 0.4
            m = random.choice(mats)
            s.add_sphere(Vec3(x, y, z), r, m)

        s.camera.origin = Vec3(0, 0.5, -5)
        s.camera.look_at = Vec3(0, -0.2, -1.5)
        s.camera.fov = 50
        s.camera.update()
        s.build_bvh()
        return s


class RayTracer:
    def __init__(self, scene: Scene, quality: RTQuality = RTQuality.MEDIUM):
        self.scene = scene
        self.quality = quality
        self.mode = RayMode.WHITTED
        self.sky_color = scene.bg_color
        self.stats = {'total_rays': 0, 'total_hits': 0, 'total_bounces': 0,
                      'misses': 0}

    def trace_pixel(self, x: int, y: int, W: int = None, H: int = None) -> Vec3:
        W = W or self.scene.camera.W
        H = H or self.scene.camera.H
        color = Vec3(0, 0, 0)
        for _ in range(self.quality.spp):
            u = (x + random.random()) / W
            v = (y + random.random()) / H
            ray = self.scene.camera.get_ray(u, v)
            if self.mode == RayMode.WHITTED:
                color = color + self._whitted(ray, self.quality.max_depth)
            elif self.mode == RayMode.PATH_TRACE:
                color = color + self._path_trace(ray, self.quality.max_depth)
            elif self.mode == RayMode.AMBIENT_OCCLUSION:
                color = color + self._ao(ray)
            else:
                color = color + self._whitted(ray, self.quality.max_depth)
        return color / self.quality.spp

    def _whitted(self, ray: Ray, depth: int) -> Vec3:
        self.stats['total_rays'] += 1
        if depth <= 0:
            return Vec3(0, 0, 0)
        hit = self.scene.hit(ray)
        if hit is None:
            self.stats['misses'] += 1
            return self.sky_color
        self.stats['total_hits'] += 1
        self.stats['total_bounces'] += 1
        mat = hit.material
        color = mat.emission * mat.emission_strength
        color = color + self.scene.ambient * mat.albedo
        shadow_attn = self._compute_direct_light(hit)
        color = color + mat.albedo * shadow_attn
        fresnel = mat.schlick(max(0.0, -ray.direction.dot(hit.normal)))
        if mat.transparency > 0 and fresnel < 0.95:
            ior_ratio = 1.0 / mat.ior if hit.front_face else mat.ior
            refracted_dir = ray.direction.refract(hit.normal, ior_ratio)
            if refracted_dir is not None:
                refracted_ray = Ray(hit.point - hit.normal * 0.001, refracted_dir.normalize())
                refracted_color = self._whitted(refracted_ray, depth - 1)
                color = color + refracted_color * mat.transparency * (1.0 - fresnel)
        if (mat.metallic > 0 or mat.specular > 0) and fresnel > 0.05:
            reflected_dir = ray.direction.reflect(hit.normal)
            reflected_ray = Ray(hit.point + hit.normal * 0.001, reflected_dir.normalize())
            reflected_color = self._whitted(reflected_ray, depth - 1)
            spec = mat.specular * (1.0 - mat.metallic) + mat.metallic
            color = color + reflected_color * spec * mat.albedo * fresnel
        return color.clamp(0, 50)

    def _path_trace(self, ray: Ray, depth: int) -> Vec3:
        self.stats['total_rays'] += 1
        throughput = Vec3(1, 1, 1)
        color = Vec3(0, 0, 0)
        current_ray = ray
        for b in range(depth):
            hit = self.scene.hit(current_ray)
            if hit is None:
                self.stats['misses'] += 1
                color = color + throughput * self.sky_color
                break
            self.stats['total_hits'] += 1
            self.stats['total_bounces'] += 1
            mat = hit.material
            if mat.emission_strength > 0:
                color = color + throughput * mat.emission * mat.emission_strength
            direct = self._compute_direct_light(hit)
            color = color + throughput * mat.albedo * direct
            scattered_dir = mat.scatter_direction(current_ray.direction, hit.normal)
            throughput = throughput * mat.albedo
            current_ray = Ray(hit.point + hit.normal * 0.001, scattered_dir)
            p = max(throughput.x, throughput.y, throughput.z)
            if b > 3:
                if random.random() > p:
                    break
                throughput = throughput / p
        return color.clamp(0, 50)

    def _ao(self, ray: Ray) -> Vec3:
        hit = self.scene.hit(ray)
        if hit is None:
            return self.sky_color
        ao = 0.0
        for _ in range(self.quality.shadow_rays):
            sample_dir = Vec3.random_on_hemisphere(hit.normal)
            ao_ray = Ray(hit.point + hit.normal * 0.001, sample_dir)
            ao_hit = self.scene.hit(ao_ray, 0.001, 2.0)
            if ao_hit is not None:
                ao += 1.0
        occlusion = 1.0 - ao / self.quality.shadow_rays
        return hit.material.albedo * max(0.1, occlusion)

    def _compute_direct_light(self, hit: HitRecord) -> Vec3:
        direct = Vec3(0, 0, 0)
        for light in self.scene.lights:
            if light.material is None or light.material.emission_strength <= 0:
                continue
            light_center = light.center
            if light.geo_type == GeometryType.TRIANGLE:
                light_center = Vec3((light.v0.x + light.v1.x + light.v2.x) / 3,
                                    (light.v0.y + light.v1.y + light.v2.y) / 3,
                                    (light.v0.z + light.v1.z + light.v2.z) / 3)
            for _ in range(self.quality.shadow_rays):
                to_light = light_center - hit.point
                dist = to_light.length()
                light_dir = to_light.normalize()
                shadow_ray = Ray(hit.point + hit.normal * 0.001, light_dir)
                shadow_hit = self.scene.hit(shadow_ray, 0.001, dist - 0.001)
                if shadow_hit is None:
                    attn = max(0.0, hit.normal.dot(light_dir))
                    light_radius = getattr(light, 'radius', 0.1) or 0.1
                    falloff = light_radius * light_radius / max(dist * dist, 0.01)
                    direct = direct + light.material.emission * (
                        light.material.emission_strength * attn * falloff)
        return direct / max(1, self.quality.shadow_rays)

    def render(self, W: int = None, H: int = None, tile_size: int = 64) -> np.ndarray:
        W = W or self.scene.camera.W
        H = H or self.scene.camera.H
        self.scene.camera.set_resolution(W, H)
        image = np.zeros((H, W, 3), dtype=np.float64)
        total = W * H
        done = 0
        for y in range(H):
            for x in range(W):
                c = self.trace_pixel(x, y, W, H)
                image[H - 1 - y, x] = c.to_list()
                done += 1
        return image

    def render_region(self, x0: int, y0: int, w: int, h: int, W: int, H: int) -> np.ndarray:
        region = np.zeros((h, w, 3), dtype=np.float64)
        for y in range(h):
            for x in range(w):
                c = self.trace_pixel(x0 + x, y0 + y, W, H)
                region[h - 1 - y, x] = c.to_list()
        return region

    def render_to_psi(self, W: int = None, H: int = None) -> List[float]:
        W = W or self.scene.camera.W
        H = H or self.scene.camera.H
        img = self.render(W, H)
        return [float(img.flat[i]) for i in range(min(len(img.flat), W * H))]


@dataclass
class RTStats:
    mode: str = "whitted"
    quality: str = "medium"
    resolution: str = "1920x1080"
    spp: int = 16
    max_depth: int = 16
    shadow_rays: int = 8
    total_rays: int = 0
    total_hits: int = 0
    total_bounces: int = 0
    misses: int = 0
    objects: int = 0
    bvh_nodes: int = 0
    render_time_s: float = 0.0
    rays_per_sec: float = 0.0
    hits_per_ray: float = 0.0

    def to_dict(self) -> Dict:
        return {
            'mode': self.mode,
            'quality': self.quality,
            'resolution': self.resolution,
            'spp': self.spp,
            'max_depth': self.max_depth,
            'shadow_rays': self.shadow_rays,
            'total_rays': self.total_rays,
            'total_hits': self.total_hits,
            'misses': self.misses,
            'objects': self.objects,
            'bvh_nodes': self.bvh_nodes,
            'render_time_s': round(self.render_time_s, 3),
            'rays_per_sec': round(self.rays_per_sec, 0),
            'mrays_per_sec': round(self.rays_per_sec / 1_000_000, 2),
            'hit_rate': round(self.total_hits / max(1, self.total_rays) * 100, 2),
        }

    def report(self) -> str:
        d = self.to_dict()
        lines = []
        lines.append('')
        lines.append(f"  Mode: {d['mode']}  Quality: {d['quality']}  "
                     f"Resolution: {d['resolution']}")
        lines.append(f"  SPP: {d['spp']}  Max Depth: {d['max_depth']}  "
                     f"Shadow Rays: {d['shadow_rays']}")
        lines.append(f"  Total Rays: {d['total_rays']:,}  Hits: {d['total_hits']:,}  "
                     f"Misses: {d['misses']:,}  Hit Rate: {d['hit_rate']}%")
        lines.append(f"  Objects: {d['objects']}  BVH Nodes: {d['bvh_nodes']}")
        lines.append(f"  Render Time: {d['render_time_s']}s  "
                     f"Rays/s: {d['mrays_per_sec']}M")
        lines.append('')
        return '\n'.join(lines)


class RTComparer:
    def __init__(self, scene: Scene):
        self.scene = scene
        self.results_2d: Dict = {}
        self.results_rt: Dict = {}
        self.results_pt: Dict = {}
        self.results_hybrid: Dict = {}

    def compare_2d_render(self, resolutions: List[Tuple[int, int]] = None) -> List[Dict]:
        resolutions = resolutions or [(426, 240), (640, 360), (854, 480),
                                       (1280, 720), (1920, 1080)]
        results = []
        renderer = Weave_render(1920, 1080)
        for w, h in resolutions:
            t0 = time.time_ns()
            rs = renderer.render_at(None, 'curve', w, h)
            dt = time.time_ns() - t0
            results.append({
                'type': '2d_raster',
                'resolution': f'{w}x{h}',
                'pixels': w * h,
                'fps': round(rs.fps, 1),
                'ms_per_frame': round(rs.avg_ms_per_frame, 2),
                'mpixels_per_sec': round(rs.mpixels_per_sec, 1),
                'gbps': round(rs.gbps, 3),
                'qis_ops': rs.qis_ops_count,
                'render_us': round(dt / 1000, 1),
            })
        self.results_2d = {'resolutions': results}
        return results

    def compare_rt_modes(self, W: int = 480, H: int = 270,
                         quality_levels: List[RTQuality] = None) -> List[Dict]:
        quality_levels = quality_levels or [RTQuality.DRAFT, RTQuality.LOW,
                                             RTQuality.MEDIUM, RTQuality.HIGH]
        results = []
        for ql in quality_levels:
            for mode in [RayMode.WHITTED, RayMode.PATH_TRACE, RayMode.AMBIENT_OCCLUSION]:
                tracer = RayTracer(self.scene, ql)
                tracer.mode = mode
                t0 = time.time()
                img = tracer.render(W, H)
                dt = time.time() - t0
                pixels = W * H
                results.append({
                    'type': mode.value,
                    'quality': ql.name,
                    'resolution': f'{W}x{H}',
                    'spp': ql.spp,
                    'max_depth': ql.max_depth,
                    'shadow_rays': ql.shadow_rays,
                    'total_rays': tracer.stats['total_rays'],
                    'render_time_s': round(dt, 3),
                    'rays_per_sec': round(tracer.stats['total_rays'] / max(dt, 0.001), 0),
                    'mrays_per_sec': round(tracer.stats['total_rays'] / max(dt, 0.001) / 1e6, 2),
                    'hit_rate': round(tracer.stats['total_hits'] / max(1, tracer.stats['total_rays']) * 100, 2),
                    'avg_bounces': round(tracer.stats['total_bounces'] / max(1, tracer.stats['total_hits']), 2),
                    'pixels_per_sec': round(pixels / max(dt, 0.001), 1),
                    'avg_ms_per_pixel': round(dt * 1000 / max(pixels, 1), 4),
                    'objects': len(self.scene.objects),
                    'bvh_nodes': self.scene._bvh.stats()['total_nodes'] if self.scene._bvh else 0,
                })
        self.results_rt = results
        return results

    def compare_resolution_ladder(self, mode: RayMode = RayMode.PATH_TRACE,
                                   quality: RTQuality = RTQuality.LOW,
                                   resolutions: List[Tuple[int, int]] = None) -> List[Dict]:
        resolutions = resolutions or [(80, 45), (160, 90), (320, 180),
                                       (480, 270), (640, 360)]
        results = []
        for w, h in resolutions:
            tracer = RayTracer(self.scene, quality)
            tracer.mode = mode
            t0 = time.time()
            img = tracer.render(w, h)
            dt = time.time() - t0
            pixels = w * h
            results.append({
                'type': mode.value,
                'quality': quality.name,
                'resolution': f'{w}x{h}',
                'pixels': pixels,
                'spp': quality.spp,
                'max_depth': quality.max_depth,
                'total_rays': tracer.stats['total_rays'],
                'render_time_s': round(dt, 3),
                'mrays_per_sec': round(tracer.stats['total_rays'] / max(dt, 0.001) / 1e6, 2),
                'hit_rate': round(tracer.stats['total_hits'] / max(1, tracer.stats['total_rays']) * 100, 2),
                'pixels_per_sec': round(pixels / max(dt, 0.001), 1),
            })
        return results

    def deep_compare(self, W: int = 480, H: int = 270) -> Dict:
        report = {}
        report['scene'] = self.scene.stats()
        report['2d_raster'] = self.compare_2d_render([(W, H)])
        report['3d_rt'] = self.compare_rt_modes(W, H, [RTQuality.DRAFT, RTQuality.LOW])
        report['rt_ladder'] = self.compare_resolution_ladder(RayMode.WHITTED, RTQuality.DRAFT,
                                                             [(W // 4, H // 4), (W // 2, H // 2), (W, H)])
        report['analysis'] = self._analyze(report)
        return report

    def full_performance_compare(self, W: int = 160, H: int = 90) -> Dict:
        report = {}
        report['scene'] = self.scene.stats()

        report['2d_raster'] = self.compare_2d_render(
            [(W, H), (W * 2, H * 2), (W * 4, H * 4)])

        report['3d_all_modes'] = self.compare_rt_modes(
            W, H, [RTQuality.DRAFT, RTQuality.LOW, RTQuality.MEDIUM, RTQuality.HIGH])

        report['whitted_ladder'] = self.compare_resolution_ladder(
            RayMode.WHITTED, RTQuality.DRAFT,
            [(W // 2, H // 2), (W, H), (W * 2, H * 2)])

        report['path_trace_ladder'] = self.compare_resolution_ladder(
            RayMode.PATH_TRACE, RTQuality.DRAFT,
            [(W // 2, H // 2), (W, H), (W * 2, H * 2)])

        report['ao_ladder'] = self.compare_resolution_ladder(
            RayMode.AMBIENT_OCCLUSION, RTQuality.DRAFT,
            [(W // 2, H // 2), (W, H), (W * 2, H * 2)])

        report['analysis'] = self._analyze_full(report)
        return report

    def _analyze_full(self, report: Dict) -> Dict:
        analysis = {}

        if report['2d_raster'] and report['3d_all_modes']:
            best_2d = report['2d_raster'][0]
            results_by_mode = {}
            for r in report['3d_all_modes']:
                mode = r['type']
                if mode not in results_by_mode:
                    results_by_mode[mode] = []
                results_by_mode[mode].append(r)

            analysis['2d_vs_3d'] = {}
            for mode, entries in results_by_mode.items():
                best_rt = min(entries, key=lambda r: r['render_time_s'])
                if best_2d['render_us'] > 0 and best_rt['render_time_s'] > 0:
                    speedup = best_2d['render_us'] / 1000 / best_rt['render_time_s']
                    analysis['2d_vs_3d'][mode] = {
                        'speedup': round(speedup, 2),
                        'winner': '2d_raster' if speedup < 1 else '3d_rt',
                        '2d_us': best_2d['render_us'],
                        'rt_s': best_rt['render_time_s'],
                    }

            analysis['mode_performance'] = {}
            for mode, entries in results_by_mode.items():
                avg_mrays = sum(e['mrays_per_sec'] for e in entries) / len(entries)
                min_mrays = min(e['mrays_per_sec'] for e in entries)
                max_mrays = max(e['mrays_per_sec'] for e in entries)
                analysis['mode_performance'][mode] = {
                    'avg_mrays': round(avg_mrays, 3),
                    'min_mrays': round(min_mrays, 3),
                    'max_mrays': round(max_mrays, 3),
                }

            analysis['quality_scaling'] = {}
            for quality in ['DRAFT', 'LOW', 'MEDIUM', 'HIGH']:
                q_entries = [r for r in report['3d_all_modes'] if r['quality'] == quality]
                if q_entries:
                    analysis['quality_scaling'][quality] = {
                        'avg_mrays': round(sum(e['mrays_per_sec'] for e in q_entries) / len(q_entries), 3),
                        'avg_time': round(sum(e['render_time_s'] for e in q_entries) / len(q_entries), 3),
                    }

        for ladder_name in ['whitted_ladder', 'path_trace_ladder', 'ao_ladder']:
            ladder = report.get(ladder_name, [])
            if len(ladder) >= 2:
                first = ladder[0]
                last = ladder[-1]
                if first['pixels_per_sec'] > 0 and last['pixels_per_sec'] > 0:
                    analysis[f'{ladder_name}_scaling'] = {
                        'small_to_large_ratio': round(last['pixels_per_sec'] / first['pixels_per_sec'], 2),
                        'small_pp': first['pixels_per_sec'],
                        'large_pp': last['pixels_per_sec'],
                        'small_mrays': first['mrays_per_sec'],
                        'large_mrays': last['mrays_per_sec'],
                    }

        return analysis

    def format_full_performance_compare(self, report: Dict = None) -> str:
        if report is None:
            report = self.full_performance_compare()
        lines = []
        lines.append('')
        lines.append('█' * 100)
        lines.append('  Weave RT Render — 3D 光线追踪全覆盖性能对比报告')
        lines.append('█' * 100)
        lines.append(f'  [场景]  {report["scene"]["name"]}  '
                     f'{report["scene"]["objects"]} objects  '
                     f'{report["scene"]["triangles"]} triangles  '
                     f'{report["scene"]["lights"]} lights')
        lines.append('─' * 100)

        lines.append('')
        lines.append('  [2D 光栅化基准]')
        lines.append(f"  {'分辨率':10s} {'FPS':>8s} {'ms/帧':>7s} {'MP/s':>8s} {'耗时(us)':>8s}")
        lines.append('  ' + '─' * 48)
        for r in report.get('2d_raster', []):
            lines.append(f"  {r['resolution']:10s} {r['fps']:>8.1f} {r['ms_per_frame']:>7.2f} "
                         f"{r['mpixels_per_sec']:>8.1f} {r['render_us']:>8.0f}")
        lines.append('  ' + '─' * 48)

        lines.append('')
        lines.append('  [3D 光线追踪: 全模式 × 全质量对比]')
        lines.append(f"  {'模式':16s} {'质量':10s} {'SPP':>4s} {'深度':>4s} {'时间(s)':>8s} "
                     f"{'MRays/s':>9s} {'命中率':>7s} {'像素/s':>10s} {'弹射':>4s}")
        lines.append('  ' + '─' * 90)
        for r in report.get('3d_all_modes', []):
            lines.append(f"  {r['type']:16s} {r['quality']:10s} {r['spp']:>4d} "
                         f"{r['max_depth']:>4d} {r['render_time_s']:>8.3f} "
                         f"{r['mrays_per_sec']:>9.2f} {r['hit_rate']:>6.1f}% "
                         f"{r['pixels_per_sec']:>10.1f} {r['avg_bounces']:>4.1f}")
        lines.append('  ' + '─' * 90)

        lines.append('')
        lines.append('  [分辨率阶梯: 全模式对比]')
        for ladder_name, mode_name in [('whitted_ladder', 'Whitted RT'),
                                        ('path_trace_ladder', 'Path Trace'),
                                        ('ao_ladder', 'Ambient Occlusion')]:
            ladder = report.get(ladder_name, [])
            lines.append(f'  --- {mode_name} ---')
            lines.append(f"  {'分辨率':10s} {'像素':>8s} {'时间(s)':>8s} {'MRays/s':>9s} "
                         f"{'像素/s':>10s} {'命中率':>7s}")
            lines.append('  ' + '─' * 58)
            for r in ladder:
                lines.append(f"  {r['resolution']:10s} {r['pixels']:>8d} {r['render_time_s']:>8.3f} "
                             f"{r['mrays_per_sec']:>9.2f} {r['pixels_per_sec']:>10.1f} "
                             f"{r['hit_rate']:>6.1f}%")
            lines.append('  ' + '─' * 58)

        analysis = report.get('analysis', {})
        if analysis.get('2d_vs_3d'):
            lines.append('')
            lines.append('  [2D vs 3D 逐模式速度对比]')
            lines.append(f"  {'模式':20s} {'倍率':>8s} {'胜者':>10s} {'2D(us)':>8s} {'3D(s)':>8s}")
            lines.append('  ' + '─' * 58)
            for mode, info in analysis['2d_vs_3d'].items():
                lines.append(f"  {mode:20s} {info['speedup']:>8.2f}x {info['winner']:>10s} "
                             f"{info['2d_us']:>8.0f} {info['rt_s']:>8.3f}")

        if mode_perf := analysis.get('mode_performance'):
            lines.append('')
            lines.append('  [各模式 MRays/s 统计]')
            lines.append(f"  {'模式':20s} {'平均':>10s} {'最小':>10s} {'最大':>10s}")
            lines.append('  ' + '─' * 54)
            for mode, perf in mode_perf.items():
                lines.append(f"  {mode:20s} {perf['avg_mrays']:>10.3f} {perf['min_mrays']:>10.3f} "
                             f"{perf['max_mrays']:>10.3f}")

        if quality_scaling := analysis.get('quality_scaling'):
            lines.append('')
            lines.append('  [质量级别缩放]')
            lines.append(f"  {'质量':10s} {'平均MRays/s':>12s} {'平均时间(s)':>12s}")
            lines.append('  ' + '─' * 38)
            for quality, info in quality_scaling.items():
                lines.append(f"  {quality:10s} {info['avg_mrays']:>12.3f} {info['avg_time']:>12.3f}")

        for sc_name in ['whitted_ladder_scaling', 'path_trace_ladder_scaling', 'ao_ladder_scaling']:
            if scaling := analysis.get(sc_name):
                lines.append(f"  [{sc_name}] {scaling['small_pp']:.0f} -> {scaling['large_pp']:.0f} pp/s  "
                             f"比率: {scaling['small_to_large_ratio']:.2f}x  "
                             f"MRays: {scaling['small_mrays']:.2f} -> {scaling['large_mrays']:.2f}")

        lines.append('█' * 100)
        return '\n'.join(lines)

    def _analyze(self, report: Dict) -> Dict:
        analysis = {}
        if report.get('2d_raster') and report.get('3d_rt'):
            best_2d = report['2d_raster'][0]
            best_rt = min(report['3d_rt'], key=lambda r: r['render_time_s'])
            if best_2d['render_us'] > 0 and best_rt['render_time_s'] > 0:
                speedup = best_2d['render_us'] / 1000 / best_rt['render_time_s']
                analysis['2d_vs_rt_speedup'] = round(speedup, 2)
                analysis['2d_vs_rt_winner'] = '2d_raster' if speedup < 1 else '3d_rt'
        rt_modes = {}
        for r in report.get('3d_rt', []):
            key = r['type']
            if key not in rt_modes:
                rt_modes[key] = []
            rt_modes[key].append(r)
        analysis['mode_performance'] = {}
        for mode, entries in rt_modes.items():
            avg_mrays = sum(e['mrays_per_sec'] for e in entries) / len(entries)
            analysis['mode_performance'][mode] = round(avg_mrays, 3)
        if report.get('rt_ladder'):
            first = report['rt_ladder'][0]
            last = report['rt_ladder'][-1]
            if first['pixels_per_sec'] > 0 and last['pixels_per_sec'] > 0:
                analysis['resolution_scaling'] = {
                    'small_to_large_ratio': round(last['pixels_per_sec'] / first['pixels_per_sec'], 2),
                    'small_pp': first['pixels_per_sec'],
                    'large_pp': last['pixels_per_sec'],
                }
        return analysis

    def format_deep_compare(self, report: Dict = None) -> str:
        if report is None:
            report = self.deep_compare()
        lines = []
        lines.append('')
        lines.append('█' * 90)
        lines.append('  Weave RT Render — 3D 光线追踪深度性能对比报告')
        lines.append('█' * 90)
        if (r2d := report.get('2d_raster')) and r2d:
            r = r2d[0]
            lines.append(f'  [2D 光栅化]  {r["resolution"]}  {r["fps"]:.1f}FPS  '
                         f'{r["ms_per_frame"]:.2f}ms  {r["mpixels_per_sec"]:.1f}MP/s  '
                         f'{r["render_us"]:.0f}us')
        lines.append(f'  [场景]  {report["scene"]["name"]}  '
                     f'{report["scene"]["objects"]} objects  '
                     f'{report["scene"]["triangles"]} triangles')
        lines.append('─' * 90)
        lines.append(f"  {'模式':16s} {'质量':10s} {'分辨率':10s} {'SPP':>4s} {'时间(s)':>8s} "
                     f"{'MRays/s':>9s} {'命中率':>7s} {'像素/s':>10s}")
        lines.append('  ' + '─' * 82)
        for r in report.get('3d_rt', []):
            lines.append(f"  {r['type']:16s} {r['quality']:10s} {r['resolution']:10s} "
                         f"{r['spp']:>4d} {r['render_time_s']:>8.3f} "
                         f"{r['mrays_per_sec']:>9.2f} {r['hit_rate']:>6.1f}% "
                         f"{r['pixels_per_sec']:>10.1f}")
        lines.append('  ' + '─' * 82)
        lines.append('')
        lines.append('  [分辨率阶梯] Path Tracing @ LOW quality')
        lines.append(f"  {'分辨率':10s} {'像素':>8s} {'时间(s)':>8s} {'MRays/s':>9s} "
                     f"{'像素/s':>10s} {'命中率':>7s}")
        lines.append('  ' + '─' * 58)
        for r in report.get('rt_ladder', []):
            lines.append(f"  {r['resolution']:10s} {r['pixels']:>8d} {r['render_time_s']:>8.3f} "
                         f"{r['mrays_per_sec']:>9.2f} {r['pixels_per_sec']:>10.1f} "
                         f"{r['hit_rate']:>6.1f}%")
        lines.append('  ' + '─' * 58)
        analysis = report.get('analysis', {})
        if analysis.get('2d_vs_rt_speedup'):
            lines.append(f"\n  [2D vs 3D 速度对比] 胜者: {analysis['2d_vs_rt_winner']}  "
                         f"倍率: {analysis['2d_vs_rt_speedup']}x")
        if mode_perf := analysis.get('mode_performance'):
            lines.append(f"  [各模式平均 MRays/s]")
            for mode, perf in mode_perf.items():
                lines.append(f"    {mode:20s}: {perf:>8.3f}")
        if scaling := analysis.get('resolution_scaling'):
            lines.append(f"  [分辨率缩放] {scaling['small_pp']:.0f} -> "
                         f"{scaling['large_pp']:.0f} 像素/s  "
                         f"比率: {scaling['small_to_large_ratio']:.2f}x")
        lines.append('█' * 90)
        return '\n'.join(lines)


def format_rt_results(results: List[Dict]) -> str:
    lines = []
    lines.append('')
    lines.append(f"  {'模式':16s} {'质量':10s} {'分辨率':10s} {'SPP':>4s} "
                 f"{'深度':>4s} {'时间(s)':>8s} {'MRays/s':>9s} {'命中率':>7s}")
    lines.append('  ' + '-' * 82)
    for r in results:
        lines.append(f"  {r['type']:16s} {r['quality']:10s} {r['resolution']:10s} "
                     f"{r['spp']:>4d} {r['max_depth']:>4d} {r['render_time_s']:>8.3f} "
                     f"{r['mrays_per_sec']:>9.2f} {r['hit_rate']:>6.1f}%")
    lines.append('  ' + '-' * 82)
    return '\n'.join(lines)


if __name__ == '__main__':
    print('[Weave RT Render v1.0] 3D 光线追踪与路径追踪渲染引擎')
    print('=' * 75)

    print('\n-- 场景构建: Three Spheres (简单场景) --')
    scene = Scene.three_spheres()
    stats = scene.stats()
    print(f"  Scene: {stats['name']}  Objects: {stats['objects']}  "
          f"Lights: {stats['lights']}  Triangles: {stats['triangles']}")
    print(f"  BVH: {stats['bvh']}")

    print('\n-- Whitted 光线追踪 --')
    tracer = RayTracer(scene, RTQuality.DRAFT)
    tracer.mode = RayMode.WHITTED
    t0 = time.time()
    img = tracer.render(200, 112)
    dt = time.time() - t0
    print(f"  Resolution: 200x112  Rays: {tracer.stats['total_rays']:,}  "
          f"Time: {dt:.3f}s  MRays/s: {tracer.stats['total_rays']/max(dt,0.001)/1e6:.2f}")

    print('\n-- Path Tracing --')
    tracer2 = RayTracer(scene, RTQuality.DRAFT)
    tracer2.mode = RayMode.PATH_TRACE
    t0 = time.time()
    img2 = tracer2.render(200, 112)
    dt2 = time.time() - t0
    print(f"  Rays: {tracer2.stats['total_rays']:,}  "
          f"Hits: {tracer2.stats['total_hits']:,}  "
          f"MRays/s: {tracer2.stats['total_rays']/max(dt2,0.001)/1e6:.2f}")

    print('\n-- 光线追踪模式对比 (DRAFT + LOW) --')
    comparer = RTComparer(scene)
    results = comparer.compare_rt_modes(160, 90, [RTQuality.DRAFT, RTQuality.LOW])
    print(format_rt_results(results))

    print('\n-- 2D 光栅化基准 --')
    results_2d = comparer.compare_2d_render([(160, 90), (320, 180), (480, 270)])
    for r in results_2d:
        print(f"  {r['resolution']:10s} {r['fps']:>8.1f}FPS  {r['ms_per_frame']:>7.2f}ms  "
              f"{r['mpixels_per_sec']:>8.1f}MP/s  {r['render_us']:>8.0f}us")

    print('\n-- 深度性能对比 (Three Spheres) --')
    comparer2 = RTComparer(Scene.three_spheres())
    report = comparer2.deep_compare(80, 45)
    print(comparer2.format_deep_compare(report))

    print('\n-- 深度性能对比 (Cornell Box) --')
    comparer3 = RTComparer(Scene.cornell_box())
    report2 = comparer3.deep_compare(80, 45)
    print(comparer3.format_deep_compare(report2))

    print('\n[PASS] Weave RT Render v1.0: 3D光线追踪/路径追踪引擎就绪')