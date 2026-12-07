"""Render a 3D Gaussian splat (the lab360 capture) from MuJoCo camera poses, on any OpenGL 3.3 GPU.

MuJoCo cannot draw Gaussian splats, and this lab's PCs have no CUDA, so this is a small rasteriser of its own:
the usual 3DGS "EWA splatting" (each Gaussian projected to a 2D ellipse with the camera's Jacobian, drawn as a
screen-space quad, alpha-blended back to front), with moderngl on an EGL context. The depth sort is done on the
CPU with numpy (~30 ms for the 385k-splat light model); everything else is on the GPU.

    from splat.renderer import SplatRenderer, load_ply
    r = SplatRenderer(load_ply("lab_light.ply"), to_world=T)   # T: 4x4 similarity splat -> MuJoCo world
    rgb, alpha = r.render(cam_pos, cam_mat, fovy, 960, 540)    # float32 (H, W, 3) premultiplied, (H, W)
    composite = rgb + (1 - alpha[..., None]) * fallback

Colour: SH degree 0 only (the light model has nothing else; for the full model the view-dependent part is
dropped). The renderer owns its own GL context; it may share a thread with mujoco.Renderer because both make
their context current before drawing.
"""

from __future__ import annotations

import numpy as np

SH_C0 = 0.28209479177387814
TEX_W = 4096          # data texture width (texels); 4 texels per splat
NEAR = 0.05           # m, splats closer to the camera are skipped

VERTEX = """
#version 330
uniform sampler2D data;
uniform int texw;
uniform mat4 view;          // world -> camera (OpenGL: x right, y up, looking along -z)
uniform vec2 focal;         // fx, fy [px]
uniform vec2 viewport;      // W, H [px]
uniform float gain;         // brightness
in vec2 corner;
in int idx;
out vec4 vcolor;
out vec2 vd;
out vec3 vconic;

vec4 fetch(int k) { return texelFetch(data, ivec2(k % texw, k / texw), 0); }

void main() {
    int i = idx * 4;
    vec4 t0 = fetch(i), t1 = fetch(i + 1), t2 = fetch(i + 2), t3 = fetch(i + 3);
    vec3 p = (view * vec4(t0.xyz, 1.0)).xyz;
    float z = -p.z;
    if (z < 0.05) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
    // world covariance: xx xy xz yy | yz zz
    mat3 S = mat3(t1.x, t1.y, t1.z,
                  t1.y, t1.w, t2.x,
                  t1.z, t2.x, t2.y);
    mat3 W = mat3(view);
    // d(fx * x / z, fy * y / z) / d(x, y, z_gl) with z = -z_gl (columns of a mat3: d/dx, d/dy, d/dz)
    mat3 J = mat3(focal.x / z, 0.0, 0.0,
                  0.0, focal.y / z, 0.0,
                  focal.x * p.x / (z * z), focal.y * p.y / (z * z), 0.0);
    mat3 T = J * W;
    mat3 C = T * S * transpose(T);
    float a = C[0][0] + 0.3, b = C[0][1], c = C[1][1] + 0.3;
    float det = a * c - b * b;
    if (det <= 1e-12) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
    vconic = vec3(c, -b, a) / det;
    float mid = 0.5 * (a + c);
    float lam = mid + sqrt(max(0.1, mid * mid - det));
    float r = ceil(3.0 * sqrt(lam));
    vec2 centre = vec2(focal.x * p.x / z, focal.y * p.y / z);
    vec2 off = corner * r;
    vd = off;
    gl_Position = vec4(2.0 * (centre + off) / viewport, 0.0, 1.0);
    vcolor = vec4(vec3(t2.z, t2.w, t3.x) * gain, t3.y);
}
"""

FRAGMENT = """
#version 330
in vec4 vcolor;
in vec2 vd;
in vec3 vconic;
out vec4 frag;
void main() {
    float power = -0.5 * (vconic.x * vd.x * vd.x + vconic.z * vd.y * vd.y) - vconic.y * vd.x * vd.y;
    if (power > 0.0) discard;
    float alpha = min(0.99, vcolor.a * exp(power));
    if (alpha < 1.0 / 255.0) discard;
    frag = vec4(vcolor.rgb * alpha, alpha);
}
"""


# ------------------------------------------------------------------------------------------------- data
def load_ply(path):
    """3DGS PLY -> dict(xyz (N,3), scale (N,3) [m, exp applied], rot (N,4) wxyz normalised, opacity (N,)
    [sigmoid applied], rgb (N,3) [0-1, SH degree 0])."""
    with open(path, "rb") as f:
        header, props, n = [], [], 0
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            header.append(line)
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                kind, name = line.split()[1], line.split()[-1]
                if kind not in ("float", "float32"):
                    raise ValueError(f"{path}: only float properties are supported, {name} is {kind}")
                props.append(name)
            elif line == "end_header":
                break
        if "binary_little_endian" not in " ".join(header):
            raise ValueError(f"{path}: not a binary little-endian PLY")
        raw = np.fromfile(f, dtype=np.float32, count=n * len(props)).reshape(n, len(props))
    col = {p: i for i, p in enumerate(props)}
    get = lambda *names: raw[:, [col[k] for k in names]]   # noqa: E731
    rot = get("rot_0", "rot_1", "rot_2", "rot_3").astype(np.float64)
    rot /= np.maximum(np.linalg.norm(rot, axis=1, keepdims=True), 1e-12)
    return dict(
        xyz=get("x", "y", "z").astype(np.float64),
        scale=np.exp(get("scale_0", "scale_1", "scale_2").astype(np.float64)),
        rot=rot,
        opacity=1.0 / (1.0 + np.exp(-raw[:, col["opacity"]].astype(np.float64))),
        rgb=np.clip(0.5 + SH_C0 * get("f_dc_0", "f_dc_1", "f_dc_2"), 0.0, 1.0),
    )


def quat_to_mat(q):
    """(N,4) wxyz -> (N,3,3)."""
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def covariances(splats):
    """(N,3,3) covariance of every splat in its own frame: R diag(s^2) R^T."""
    R = quat_to_mat(splats["rot"])
    M = R * splats["scale"][:, None, :]
    return M @ np.transpose(M, (0, 2, 1))


def similarity(scale=1.0, R=None, t=None):
    T = np.eye(4)
    T[:3, :3] = scale * (np.eye(3) if R is None else np.asarray(R, float))
    T[:3, 3] = 0.0 if t is None else np.asarray(t, float)
    return T


def transform_splats(splats, T, cov=None):
    """Splats moved by a 4x4 similarity T (uniform scale): positions and covariances in the new frame."""
    A = T[:3, :3]
    cov = covariances(splats) if cov is None else cov
    return dict(xyz=splats["xyz"] @ A.T + T[:3, 3], cov=A @ cov @ A.T, opacity=splats["opacity"], rgb=splats["rgb"])


def crop(world, boxes, keep_inside=False):
    """Drop the splats inside any of `boxes` (each {"center": xyz, "half": xyz, "yaw": rad}, world frame), or
    keep only those inside when keep_inside."""
    inside = np.zeros(len(world["xyz"]), bool)
    for b in boxes:
        c, h, yaw = np.asarray(b["center"], float), np.asarray(b["half"], float), float(b.get("yaw", 0.0))
        d = world["xyz"] - c
        cs, sn = np.cos(yaw), np.sin(yaw)
        local = np.stack([cs * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + cs * d[:, 1], d[:, 2]], 1)
        inside |= np.all(np.abs(local) <= h, axis=1)
    keep = inside if keep_inside else ~inside
    return {k: v[keep] for k, v in world.items()}


def view_matrix(cam_pos, cam_mat):
    """MuJoCo camera (data.cam_xpos, data.cam_xmat: columns = camera x right, y up, z back) -> 4x4 world->camera."""
    R = np.asarray(cam_mat, float).reshape(3, 3)
    V = np.eye(4)
    V[:3, :3] = R.T
    V[:3, 3] = -R.T @ np.asarray(cam_pos, float)
    return V


def focal(fovy_deg, height):
    f = 0.5 * height / np.tan(np.radians(fovy_deg) / 2)
    return f, f


# --------------------------------------------------------------------------------------------- renderer
class SplatRenderer:
    def __init__(self, world, max_size=(1280, 720), backend="egl"):
        """world: splats already in the MuJoCo world frame (transform_splats / crop output)."""
        import os
        import moderngl
        self.mgl = moderngl
        if backend == "egl":
            # the same GPU as MuJoCo's offscreen rendering (MUJOCO_EGL_DEVICE_ID): pick one that does not drive
            # the screen, or the desktop starves while recording
            dev = int(os.environ.get("MUJOCO_EGL_DEVICE_ID", 0))
            self.ctx = moderngl.create_context(standalone=True, backend="egl", device_index=dev)
        else:
            self.ctx = moderngl.create_context(standalone=True, backend=backend) if backend else \
                moderngl.create_context(standalone=True)
        self.prog = self.ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        corners = np.array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1], np.float32)
        self.corner_buf = self.ctx.buffer(corners.tobytes())
        self.max_size = tuple(max_size)
        self.fbos = {}
        self.tex = None
        self.order_buf = None
        self.vao = None
        self.set_splats(world)

    def set_splats(self, world):
        """Upload a (new) set of world-frame splats, e.g. after moving the alignment."""
        n = len(world["xyz"])
        self.xyz = np.asarray(world["xyz"], np.float64)
        cov = world["cov"]
        data = np.zeros((n, 16), np.float32)
        data[:, 0:3] = self.xyz
        data[:, 4:8] = np.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1]], 1)
        data[:, 8:10] = np.stack([cov[:, 1, 2], cov[:, 2, 2]], 1)
        data[:, 10:13] = world["rgb"]
        data[:, 13] = world["opacity"]
        # bounding radius per splat (3 sigma of its largest axis) for culling
        self.radius = 3.0 * np.sqrt(np.maximum(np.linalg.eigvalsh(cov)[:, -1], 0.0))
        rows = int(np.ceil(4 * n / TEX_W))
        tex_data = np.zeros((rows * TEX_W, 4), np.float32)
        tex_data[: 4 * n] = data.reshape(n * 4, 4)
        with self.ctx:
            if self.tex is not None:
                self.tex.release()
            self.tex = self.ctx.texture((TEX_W, rows), 4, tex_data.tobytes(), dtype="f4")
            self.tex.filter = (self.mgl.NEAREST, self.mgl.NEAREST)
            if self.order_buf is not None:
                self.order_buf.release()
            self.order_buf = self.ctx.buffer(reserve=max(4, 4 * n))
            if self.vao is not None:
                self.vao.release()
            self.vao = self.ctx.vertex_array(self.prog, [(self.corner_buf, "2f", "corner"),
                                                         (self.order_buf, "1i/i", "idx")])
        self.n = n

    def _fbo(self, w, h):
        """One framebuffer per image size, kept for good: the cameras take turns with different sizes, and
        re-creating it each time leaked GPU memory (releasing a moderngl framebuffer does not release its
        attachments): about 2.5 GB per recorded episode."""
        fbo = self.fbos.get((w, h))
        if fbo is None:
            fbo = self.fbos[(w, h)] = self.ctx.simple_framebuffer((w, h), components=4, dtype="f4")
        return fbo

    def visible_order(self, V, fx, fy, w, h):
        """Indices of the splats in front of the camera and near the image, far to near."""
        p = self.xyz @ V[:3, :3].T + V[:3, 3]
        z = -p[:, 2]
        r = self.radius
        ok = z > NEAR
        zs = np.maximum(z, NEAR)
        ok &= np.abs(p[:, 0]) - r <= zs * (0.5 * w / fx) + r
        ok &= np.abs(p[:, 1]) - r <= zs * (0.5 * h / fy) + r
        idx = np.flatnonzero(ok)
        return idx[np.argsort(-z[idx], kind="stable")].astype(np.int32)

    def render(self, cam_pos, cam_mat, fovy, width, height, gain=1.0):
        """Premultiplied RGB (H, W, 3) float32 in [0, 1] and coverage alpha (H, W), image row 0 at the top."""
        V = view_matrix(cam_pos, cam_mat)
        fx, fy = focal(fovy, height)
        order = self.visible_order(V, fx, fy, width, height)
        with self.ctx:
            fbo = self._fbo(width, height)
            fbo.use()
            fbo.clear(0.0, 0.0, 0.0, 0.0)
            if len(order):
                self.order_buf.write(order.tobytes())
                self.ctx.enable(self.mgl.BLEND)
                self.ctx.disable(self.mgl.DEPTH_TEST)
                self.ctx.blend_func = (self.mgl.ONE, self.mgl.ONE_MINUS_SRC_ALPHA)
                self.tex.use(0)
                self.prog["data"].value = 0
                self.prog["texw"].value = TEX_W
                self.prog["view"].write(V.T.astype(np.float32).tobytes())   # GL is column-major
                self.prog["focal"].value = (fx, fy)
                self.prog["viewport"].value = (float(width), float(height))
                self.prog["gain"].value = float(gain)
                self.vao.render(self.mgl.TRIANGLES, vertices=6, instances=len(order))
            img = np.frombuffer(fbo.read(components=4, dtype="f4"), np.float32).reshape(height, width, 4)[::-1]
        return np.ascontiguousarray(img[..., :3]), np.ascontiguousarray(img[..., 3])

    def release(self):
        for fbo in self.fbos.values():
            for att in list(fbo.color_attachments) + [fbo.depth_attachment]:
                if att is not None:
                    att.release()
            fbo.release()
        for obj in (self.vao, self.order_buf, self.tex, self.corner_buf, self.prog):
            if obj is not None:
                obj.release()
        self.ctx.release()


# ------------------------------------------------------------------------------------------- reference
def render_reference(world, cam_pos, cam_mat, fovy, width, height):
    """Slow numpy version of SplatRenderer.render (same maths, per pixel), for tests on a few splats."""
    V = view_matrix(cam_pos, cam_mat)
    fx, fy = focal(fovy, height)
    p = world["xyz"] @ V[:3, :3].T + V[:3, 3]
    z = -p[:, 2]
    order = [i for i in np.argsort(-z) if z[i] > NEAR]
    ys, xs = np.mgrid[0:height, 0:width]
    px = xs + 0.5 - width / 2.0                 # pixel centres, y up, relative to the principal point
    py = height / 2.0 - (ys + 0.5)
    rgb = np.zeros((height, width, 3))
    alpha = np.zeros((height, width))
    W = V[:3, :3]
    for i in order:
        x, y, zz = p[i, 0], p[i, 1], z[i]
        J = np.array([[fx / zz, 0, fx * x / zz ** 2], [0, fy / zz, fy * y / zz ** 2]])
        T = J @ W
        C = T @ world["cov"][i] @ T.T + 0.3 * np.eye(2)
        conic = np.linalg.inv(C)
        dx, dy = px - fx * x / zz, py - fy * y / zz
        power = -0.5 * (conic[0, 0] * dx * dx + conic[1, 1] * dy * dy) - conic[0, 1] * dx * dy
        a = np.minimum(0.99, world["opacity"][i] * np.exp(power))
        mid = 0.5 * (C[0, 0] + C[1, 1])
        lam = mid + np.sqrt(max(0.1, mid * mid - np.linalg.det(C)))
        r = np.ceil(3 * np.sqrt(lam))
        a = np.where((power <= 0) & (a >= 1 / 255) & (np.abs(dx) <= r) & (np.abs(dy) <= r), a, 0.0)
        rgb = world["rgb"][i] * a[..., None] + (1 - a[..., None]) * rgb
        alpha = a + (1 - a) * alpha
    return rgb.astype(np.float32), alpha.astype(np.float32)
