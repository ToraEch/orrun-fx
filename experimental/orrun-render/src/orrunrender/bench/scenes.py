"""Benchmark scenes (see the design page, "What better than Cycles means").

Each function returns a Scene that both Orrun Render and Cycles render. R1 adds:
- ``cornell``  B1: the Cornell box, meshes only (target 2: agree with Cycles where both are right).
- ``furnace``  white furnace: a grey sphere (mesh or splat surfels) in a uniform white environment.
  A convex Lambertian object there must look exactly ``albedo * environment`` (target 1).
- ``hybrid``   B7-lite: splat surfels in a mesh room, lit by a mesh light; the surfels and meshes
  shadow and hide each other (target 6). Cycles renders the surfels as disc meshes whose shader mixes a
  Transparent BSDF by the same Gaussian alpha, so both renderers should agree.
R2 adds ``chart`` (B2, spectral colour). R3 adds:
- ``skin``     B4: subsurface "skin" on a head-sized sphere and a thin ear-like ellipsoid lit from behind,
  so light shows through the thin part. ``kind="mesh"`` is the polygon reference (both renderers);
  ``kind="surfel"`` is the same shapes as closed shells of 2D surfels (ours; Cycles gets disc meshes).
"""

from __future__ import annotations

import math

import numpy as np

from ..scene import Camera, Gaussians, Scene, quad, quat_from_axis_angle, uv_sphere


def cornell(width: int = 128, height: int = 128, max_bounces: int = 8) -> Scene:
    s = Scene(camera=Camera(position=(0.0, -3.9, 1.0), target=(0.0, 0.0, 1.0), fov_deg=39.3,
                            width=width, height=height), max_bounces=max_bounces)
    white = s.add_material((0.73, 0.73, 0.73))
    red = s.add_material((0.65, 0.05, 0.05))
    green = s.add_material((0.12, 0.45, 0.15))
    light = s.add_material((0.78, 0.78, 0.78), emission=(17.0, 12.0, 4.0))
    s.add_mesh("floor", *quad((-1, -1, 0), (2, 0, 0), (0, 2, 0)), white)
    s.add_mesh("ceiling", *quad((-1, -1, 2), (0, 2, 0), (2, 0, 0)), white)
    s.add_mesh("back", *quad((-1, 1, 0), (2, 0, 0), (0, 0, 2)), white)
    s.add_mesh("left", *quad((-1, -1, 0), (0, 2, 0), (0, 0, 2)), red)
    s.add_mesh("right", *quad((1, -1, 0), (0, 0, 2), (0, 2, 0)), green)
    s.add_mesh("light", *quad((-0.25, -0.2, 1.995), (0.5, 0, 0), (0, 0.4, 0)), light)
    from ..scene import box

    def rotated_box(center, size, angle):
        v, t = box(-np.asarray(size) / 2, np.asarray(size) / 2)
        c, si = math.cos(angle), math.sin(angle)
        r = np.array([[c, -si, 0], [si, c, 0], [0, 0, 1]])
        return v @ r.T + np.asarray(center), t

    s.add_mesh("tall_box", *rotated_box((-0.33, 0.3, 0.6), (0.6, 0.6, 1.2), math.radians(18)), white)
    s.add_mesh("short_box", *rotated_box((0.35, -0.3, 0.3), (0.6, 0.6, 0.6), math.radians(-17)), white)
    return s


def sphere_surfels(center, radius: float, count: int, albedo, opacity: float = 1.0, coverage: float = 2.2) -> Gaussians:
    """Flat surfels tangent to a sphere, spread evenly (Fibonacci sphere). ``coverage`` sets disc size
    against spacing, so the shell is closed and light can't leak between discs."""
    i = np.arange(count) + 0.5
    phi = np.arccos(1 - 2 * i / count)
    theta = math.pi * (1 + 5**0.5) * i
    n = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    pos = np.asarray(center) + radius * n
    spacing = radius * math.sqrt(4 * math.pi / count)
    sigma = coverage * spacing / CUTOFF_FOR_SPACING
    rots = np.array([_quat_z_to(v) for v in n])
    scales = np.column_stack([np.full(count, sigma), np.full(count, sigma), np.zeros(count)])
    return Gaussians(pos, scales, rots, np.full(count, opacity), np.tile(np.asarray(albedo, dtype=float), (count, 1)))


CUTOFF_FOR_SPACING = 3.0


def ellipsoid_surfels(center, radii, count: int, albedo, opacity: float = 1.0, coverage: float = 2.2) -> Gaussians:
    """Flat surfels tangent to an axis-aligned ellipsoid, normals outward. Each disc is sized from the
    area its Fibonacci point covers, so thin and wide parts are closed alike."""
    a = np.asarray(radii, dtype=np.float64)
    i = np.arange(count) + 0.5
    phi = np.arccos(1 - 2 * i / count)
    theta = math.pi * (1 + 5**0.5) * i
    u = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    pos = np.asarray(center) + u * a
    g = u / a  # gradient of the implicit function: the outward normal
    gn = np.linalg.norm(g, axis=1)
    normals = g / gn[:, None]
    area = (4 * math.pi / count) * np.prod(a) * gn  # unit-sphere patch mapped onto the ellipsoid
    sigma = coverage * np.sqrt(area) / CUTOFF_FOR_SPACING
    rots = np.array([_quat_z_to(v) for v in normals])
    scales = np.column_stack([sigma, sigma, np.zeros(count)])
    return Gaussians(pos, scales, rots, np.full(count, opacity), np.tile(np.asarray(albedo, dtype=float), (count, 1)))


def _quat_z_to(v) -> np.ndarray:
    """Quaternion turning +Z onto unit vector v."""
    z = np.array([0.0, 0.0, 1.0])
    v = np.asarray(v, dtype=float)
    c = float(np.dot(z, v))
    if c > 1 - 1e-9:
        return np.array([1.0, 0, 0, 0])
    if c < -1 + 1e-9:
        return np.array([0.0, 1.0, 0, 0])
    axis = np.cross(z, v)
    return quat_from_axis_angle(axis, math.acos(c))


def furnace(kind: str = "mesh", albedo: float = 0.8, width: int = 64, height: int = 64) -> Scene:
    s = Scene(camera=Camera(position=(0, -3, 0), target=(0, 0, 0), fov_deg=40, width=width, height=height),
              environment=(1.0, 1.0, 1.0), max_bounces=32)
    if kind == "mesh":
        m = s.add_material((albedo,) * 3)
        s.add_mesh("sphere", *uv_sphere((0, 0, 0), 0.8, 48, 96), m)
    elif kind == "surfel":
        s.add_gaussians(sphere_surfels((0, 0, 0), 0.8, 6000, (albedo,) * 3, opacity=1.0))
    elif kind == "gaussian":
        # one opaque round 3D Gaussian: every ray that stops on it sees a convex shape lit by a white sky
        s.add_gaussians(Gaussians([[0, 0, 0]], [[0.3, 0.3, 0.3]], [[1, 0, 0, 0]], [1.0], [[albedo] * 3]))
    else:
        raise ValueError(f"unknown furnace kind {kind!r}")
    return s


def hybrid(width: int = 128, height: int = 128, max_bounces: int = 8, opacity: float = 0.9) -> Scene:
    """Splat surfels and meshes in one room: a surfel sphere and a translucent surfel sheet beside a
    mesh box, a mesh light above. Tests both shadow directions and depth order."""
    s = Scene(camera=Camera(position=(0.0, -3.6, 1.1), target=(0.0, 0.0, 0.7), fov_deg=45,
                            width=width, height=height), max_bounces=max_bounces)
    white = s.add_material((0.7, 0.7, 0.7))
    blue = s.add_material((0.15, 0.25, 0.7))
    light = s.add_material((0.0, 0.0, 0.0), emission=(12.0, 11.0, 9.0))
    s.add_mesh("floor", *quad((-2, -2, 0), (4, 0, 0), (0, 4, 0)), white)
    s.add_mesh("back", *quad((-2, 1.5, 0), (4, 0, 0), (0, 0, 3)), white)
    s.add_mesh("light", *quad((-0.4, -0.6, 2.4), (0, 0.8, 0), (0.8, 0, 0)), light)
    from ..scene import box

    s.add_mesh("box", *box((0.25, -0.2, 0.0), (0.85, 0.4, 0.7)), blue)
    # an opaque splat sphere (skin-like orange) on the left, casting a shadow on the floor and box
    s.add_gaussians(sphere_surfels((-0.45, 0.0, 0.45), 0.42, 2500, (0.8, 0.45, 0.3), opacity=1.0))
    # a translucent splat sheet in front of the box: the box shows through it, and it casts a soft shadow
    xs, zs = np.meshgrid(np.linspace(0.15, 0.95, 9), np.linspace(0.85, 1.45, 7))
    n = xs.size
    # every disc at its own depth (1 mm steps): Cycles counts exactly coplanar, overlapping transparent
    # faces only once (measured: a 5x5 overlapping sheet let through 0.43 of the light instead of 0.08),
    # while Orrun Render counts every one; real splat sheets are never exactly coplanar
    depth = np.random.default_rng(7).permutation(n) - n // 2
    pos = np.column_stack([xs.ravel(), -0.5 + 0.001 * depth, zs.ravel()])
    rot = np.tile(quat_from_axis_angle((1, 0, 0), math.pi / 2), (n, 1))  # disc normal along -Y (faces the camera)
    scales = np.column_stack([np.full(n, 0.06), np.full(n, 0.06), np.zeros(n)])
    s.add_gaussians(Gaussians(pos, scales, rot, np.full(n, opacity * 0.6), np.tile([0.3, 0.75, 0.35], (n, 1))))
    return s


# ColorChecker Classic patch colours (8-bit sRGB, the widely published BabelColor averages), row by row
COLORCHECKER_SRGB8 = [
    (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
    (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
    (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
    (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52),
]


def srgb8_to_linear(c) -> np.ndarray:
    x = np.asarray(c, dtype=np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def chart(width: int = 192, height: int = 128, light: str = "d65", max_bounces: int = 4) -> Scene:
    """B2: a 6 x 4 colour chart on a dark board, lit by one large light behind the camera. ``light`` is
    ``d65`` (daylight white) or ``a`` (tungsten: a 2856 K blackbody, CIE illuminant A). Spectral renders
    differ from RGB ones here: the light's spectrum times each patch's spectrum is not RGB times RGB."""
    s = Scene(camera=Camera(position=(0.0, -2.2, 0.0), target=(0.0, 0.0, 0.0), fov_deg=34.0,
                            width=width, height=height), max_bounces=max_bounces)
    board = s.add_material((0.03, 0.03, 0.03))
    s.add_mesh("board", *quad((-0.8, 0.01, -0.55), (1.6, 0, 0), (0, 0, 1.1)), board)
    size, gap = 0.2, 0.04
    for i, rgb8 in enumerate(COLORCHECKER_SRGB8):
        r, c = divmod(i, 6)
        x0 = -3 * (size + gap) + gap / 2 + c * (size + gap)
        z0 = 2 * (size + gap) - gap / 2 - (r + 1) * (size + gap) + gap
        m = s.add_material(tuple(srgb8_to_linear(rgb8)))
        s.add_mesh(f"patch{i}", *quad((x0, 0.0, z0), (size, 0, 0), (0, 0, size)), m)
    if light == "d65":
        lm = s.add_material((0, 0, 0), emission=(6.0, 6.0, 6.0))
    elif light == "a":
        lm = s.add_material((0, 0, 0), emission=(6.0, 6.0, 6.0), blackbody_k=2856.0)
    else:
        raise ValueError(f"unknown light {light!r}")
    s.add_mesh("light", *quad((-1.0, -2.6, -0.8), (2.0, 0, 0), (0, 0, 1.6)), lm)
    return s


def chart_patch_centres(scene: Scene) -> list[tuple[int, int]]:
    """Pixel (row, column) of each patch centre in the chart scene's image."""
    cam = scene.camera
    pos, right, up, fwd = cam.basis()
    tan_half = math.tan(math.radians(cam.fov_deg) / 2)
    out = []
    for mesh in scene.meshes:
        if not mesh.name.startswith("patch"):
            continue
        c = mesh.vertices.mean(axis=0) - pos
        x = np.dot(c, right) / np.dot(c, fwd) / tan_half
        y = np.dot(c, up) / np.dot(c, fwd) / (tan_half * cam.height / cam.width)
        out.append((int((1 - y) / 2 * cam.height), int((x + 1) / 2 * cam.width)))
    return out


# B4 skin parameters: a skin-like colour and mean free paths in proportion to a 0.5 m "head" (real skin
# has about (1.0, 0.4, 0.2) mm mean free paths against a ~0.1 m head; the bench is 5x more translucent so
# the thin part glows and differences show)
SKIN_ALBEDO = (0.8, 0.5, 0.38)
SKIN_RADIUS = (0.12, 0.05, 0.025)
HEAD = ((-0.3, 0.0, 0.55), 0.45)
EAR = ((0.45, 0.1, 0.6), (0.3, 0.05, 0.34))


def skin(width: int = 128, height: int = 128, kind: str = "mesh", max_bounces: int = 8,
         surfels: int = 24000) -> Scene:
    s = Scene(camera=Camera(position=(0.15, -2.6, 0.75), target=(0.1, 0.0, 0.55), fov_deg=42,
                            width=width, height=height), environment=(0.04, 0.045, 0.05), max_bounces=max_bounces)
    floor = s.add_material((0.45, 0.45, 0.45))
    key = s.add_material((0.0, 0.0, 0.0), emission=(6.0, 5.6, 5.2))
    s.add_mesh("floor", *quad((-2, -2, 0), (4, 0, 0), (0, 4, 0)), floor)
    # a back light hidden behind the ear (it shows through the thin part) and a soft key from front left
    s.add_mesh("back", *quad((0.33, 0.55, 0.45), (0.24, 0, 0), (0, 0, 0.3)), key)
    fill = s.add_material((0.0, 0.0, 0.0), emission=(3.0, 3.0, 3.2))
    s.add_mesh("key", *quad((-1.4, -1.6, 0.5), (0.9, 0, 0), (0, 0, 0.9)), fill)
    if kind == "mesh":
        m = s.add_material(SKIN_ALBEDO, subsurface=1.0, subsurface_radius=SKIN_RADIUS)
        s.add_mesh("head", *uv_sphere(HEAD[0], HEAD[1], 64, 128), m)
        v, t = uv_sphere((0, 0, 0), 1.0, 64, 128)
        s.add_mesh("ear", v * np.asarray(EAR[1]) + np.asarray(EAR[0]), t, m)
    elif kind == "surfel":
        n_head = int(surfels * 0.6)
        head = ellipsoid_surfels(HEAD[0], (HEAD[1],) * 3, n_head, SKIN_ALBEDO)
        ear = ellipsoid_surfels(EAR[0], EAR[1], surfels - n_head, SKIN_ALBEDO)
        g = Gaussians.concat([head, ear])
        g.subsurface[:] = 1.0
        g.subsurface_radius[:] = SKIN_RADIUS
        s.add_gaussians(g)
    else:
        raise ValueError(f"unknown skin kind {kind!r}")
    return s


SCENES = {"cornell": cornell, "furnace": furnace, "hybrid": hybrid, "chart": chart, "skin": skin}
