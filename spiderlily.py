import argparse
import math
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame

def clamp01(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else x

def smooth(x):
    x = clamp01(x)
    return x * x * (3 - 2 * x)

def ease_out(x):
    x = clamp01(x)
    return 1 - (1 - x) ** 3

def ease_back(x):
    x = clamp01(x)
    c1 = 1.1
    return 1 + (c1 + 1) * (x - 1) ** 3 + c1 * (x - 1) ** 2

def lerp(a, b, t):
    return a + (b - a) * t

def smooth_np(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)

def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)

def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)

def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)

def make_palette(stops):
    xs = np.array([s[0] for s in stops], np.float32)
    cs = np.array([s[1] for s in stops], np.float32)

    def f(b):
        return np.stack([np.interp(b, xs, cs[:, i]) for i in range(3)], -1)

    return f

PAL_PETAL = make_palette([
    (0.00, (18, 0, 4)), (0.28, (125, 6, 32)), (0.58, (228, 32, 66)),
    (0.84, (255, 92, 122)), (1.08, (255, 185, 200)), (1.42, (255, 244, 246)),
])
PAL_STEM = make_palette([
    (0.00, (0, 18, 6)), (0.30, (10, 105, 36)), (0.60, (40, 195, 76)),
    (0.90, (110, 240, 130)), (1.30, (205, 255, 212)),
])

UNIT_FACTOR = 0.245
STEM_H = 2.7
CAM_D = 6.8
LIGHT = normalize(np.array([-0.55, 0.72, 0.42], np.float32))

NPET, NU, NS = 6, 120, 32
U = np.linspace(0, 1, NU, dtype=np.float32)
S = np.linspace(-1, 1, NS, dtype=np.float32)
_rng = np.random.default_rng(11)
PET_AZ = np.radians(np.array([20, 80, 140, 200, 260, 320], np.float32))
PET_TH0 = np.radians(np.array([52, 46, 54, 66, 70, 62], np.float32))
PET_TH1 = np.radians(np.array([-50, -65, -45, -5, 5, -15], np.float32))
PET_PW = np.array([2.6, 2.2, 2.8, 2.4, 2.0, 2.6], np.float32)
PET_L = np.array([1.50, 1.42, 1.50, 1.48, 1.40, 1.50], np.float32)
PET_W = np.array([0.21, 0.22, 0.20, 0.22, 0.20, 0.21], np.float32)
PET_PH = _rng.uniform(0, 6.28, NPET).astype(np.float32)
_D = np.stack([np.cos(PET_AZ), np.zeros(NPET), np.sin(PET_AZ)], -1).astype(np.float32)[:, None, None, :]
_B = np.stack([-np.sin(PET_AZ), np.zeros(NPET), np.cos(PET_AZ)], -1).astype(np.float32)[:, None, None, :]
_UP = np.array([0, 1, 0], np.float32)
_WPROF = (np.clip(np.sin(np.pi * U ** 0.76), 0, None) ** 0.75 + 0.04).astype(np.float32)
_VEIN = (0.48 + 0.62 * np.abs(np.cos(S * np.pi * 2.5)) ** 1.6).astype(np.float32)
_EMIS_U = (np.exp(-(U / 0.13) ** 2) * 0.55 + smooth_np(U, 0.88, 1.0) * 0.82).astype(np.float32)

ST_CFG = np.array([
    [250, 0.45, 1.70], [330, 1.10, 1.50], [190, 1.60, 0.95], [10, 1.70, 0.85],
    [290, 0.90, 1.60], [120, 1.25, 1.05], [60, 1.40, 1.00],
], np.float32)
NST, NT, NBLOB = len(ST_CFG), 200, 40
TT = np.linspace(0.08, 1, NT, dtype=np.float32)

NV, NRING = 130, 14

def build_stem():
    v = np.linspace(0, 1, NV, dtype=np.float32)[:, None]
    th = np.linspace(0, 2 * np.pi, NRING, endpoint=False, dtype=np.float32)[None, :]
    cx = 0.05 * np.sin(v * 2.0 + 0.3)
    cz = 0.03 * np.sin(v * 3.0)
    r = 0.075 * (1 - 0.2 * v)
    x = cx + r * np.cos(th)
    z = cz + r * np.sin(th)
    y = -v * STEM_H + 0 * th
    P = np.stack([x, y, z], -1).reshape(-1, 3)
    N = np.stack([np.cos(th) + 0 * v, 0 * v + 0 * th, np.sin(th) + 0 * v], -1).reshape(-1, 3)

    g = _rng.normal(size=(420, 3)).astype(np.float32)
    g = normalize(g)
    Po = g * np.array([0.11, 0.14, 0.11], np.float32) + np.array([0.0, -0.09, 0.0], np.float32)
    No = normalize(g)
    return (np.concatenate([P, Po]).astype(np.float32),
            np.concatenate([N, No]).astype(np.float32))

STEM_P, STEM_N = build_stem()

def build_petals(t, go):
    flut = np.sin(t * np.array([1.1, 0.9, 1.3, 1.0, 0.8, 1.2], np.float32) + PET_PH)
    th0 = lerp(np.radians(86), PET_TH0, go) + 0.03 * flut * go
    th1 = lerp(np.radians(82), PET_TH1, go ** 1.4) + 0.08 * flut * go
    L = PET_L * (0.45 + 0.55 * go)
    Wd = PET_W * (0.5 + 0.5 * go)
    th = th0[:, None, None] + (th1 - th0)[:, None, None] * (U[None, :, None] ** PET_PW[:, None, None])
    du = 1.0 / (NU - 1)
    dr = np.cos(th) * L[:, None, None] * du
    dh = np.sin(th) * L[:, None, None] * du
    r = np.cumsum(dr, 1) - dr[:, :1]
    h = np.cumsum(dh, 1) - dh[:, :1]
    C = _D * r[..., None] + _UP * h[..., None]
    npl = -np.sin(th)[..., None] * _D + np.cos(th)[..., None] * _UP
    w = Wd[:, None, None] * _WPROF[None, :, None]
    s = S[None, None, :]
    u = U[None, :, None]
    ph = PET_PH[:, None, None]
    rip = 0.045 * go * u * (0.3 + np.abs(s)) ** 1.3 * np.sin(2 * np.pi * 2.6 * u + ph + t * 0.9)
    ruf = 0.026 * go * np.abs(s) ** 2.5 * np.sin(2 * np.pi * 9 * u + ph * 2 - t * 1.4)
    cup = -0.072 * go * (1 - s * s) * u
    off = (rip + ruf + cup)[..., None]
    P = C + _B * (s * w)[..., None] + off * npl
    dPu = np.gradient(P, axis=1)
    dPs = np.gradient(P, axis=2)
    N = normalize(np.cross(dPu, dPs))
    edge = smooth_np(np.abs(S), 0.78, 1.0)[None, None, :] * smooth_np(U, 0.12, 0.45)[None, :, None] * 0.45
    emis = _EMIS_U[None, :, None] + edge
    vein = np.broadcast_to(_VEIN[None, None, :], (NPET, NU, NS))
    emis = np.broadcast_to(emis, (NPET, NU, NS))
    return (P.reshape(-1, 3).astype(np.float32), N.reshape(-1, 3).astype(np.float32),
            emis.reshape(-1).astype(np.float32), vein.reshape(-1))

def build_stamens(t, g):
    az = np.radians(ST_CFG[:, 0])
    R, Hh = ST_CFG[:, 1], ST_CFG[:, 2]
    d = np.stack([np.cos(az), np.zeros(NST), np.sin(az)], -1).astype(np.float32)
    up = _UP[None, :]
    k = np.arange(NST, dtype=np.float32)
    wob = np.stack([np.sin(t * 0.9 + k), 0.5 * np.sin(t * 1.3 + k * 2), np.sin(t * 0.7 + k * 3)], -1) * 0.045
    P0 = np.broadcast_to(np.array([0, 0.05, 0], np.float32), (NST, 3))
    P1 = d * (0.10 * R)[:, None] + up * (0.55 * Hh)[:, None]
    P2 = d * (0.55 * R)[:, None] + up * (0.95 * Hh)[:, None] + wob
    P3 = d * R[:, None] + up * Hh[:, None] + wob * 1.5
    tt = (TT[None, :] * g)
    a, b, c, e = (1 - tt) ** 3, 3 * (1 - tt) ** 2 * tt, 3 * (1 - tt) * tt ** 2, tt ** 3
    pts = (a[..., None] * P0[:, None] + b[..., None] * P1[:, None]
           + c[..., None] * P2[:, None] + e[..., None] * P3[:, None])
    end = pts[:, -1:, :]
    blob = end + BLOB_OFF * min(1.0, g * 1.2)
    strands = np.concatenate([pts, pts + np.array([0.026, 0, 0], np.float32),
                              pts + np.array([-0.026, 0, 0], np.float32),
                              pts + np.array([0, -0.032, 0], np.float32),
                              pts + np.array([0, 0.032, 0], np.float32)], 1)
    emis_f = np.broadcast_to(smooth_np(TT, 0.80, 1.0)[None, :], (NST, NT))
    emis = np.concatenate([emis_f] * 5 + [np.full((NST, NBLOB), 1.25, np.float32)], 1)
    return (np.concatenate([strands, blob], 1).reshape(-1, 3).astype(np.float32), emis.reshape(-1))

BLOB_OFF = (_rng.normal(size=(NST, NBLOB, 3)) * np.array([0.020, 0.030, 0.020])).astype(np.float32)

def make_font(names, size, bold):
    for n in names:
        path = pygame.font.match_font(n, bold=bold)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, int(size * 1.3))

FONT_CANDIDATES = ["consolas", "menlo", "dejavusansmono", "couriernew", "lucidaconsole",
                   "liberationmono", "monospace", "courier"]

def build_atlas(chars, cw, ch, font):
    atlas = np.zeros((len(chars), ch, cw), np.float32)
    for i, c in enumerate(chars):
        if c == " ":
            continue
        surf = font.render(c, True, (255, 255, 255), (0, 0, 0))
        arr = pygame.surfarray.array3d(surf)[:, :, 0].T.astype(np.float32) / 255.0
        gh, gw = arr.shape
        ox, oy = (cw - gw) // 2, (ch - gh) // 2
        y0, y1 = max(0, oy), min(ch, oy + gh)
        x0, x1 = max(0, ox), min(cw, ox + gw)
        atlas[i, y0:y1, x0:x1] = arr[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    atlas = np.clip(atlas * 1.35, 0, 1) ** 0.8
    return atlas

class Scene:
    def __init__(self, W, H, cell, text, bloom, fullscreen=False):
        self.W, self.H = W, H
        self.CW = max(3, int(cell))
        self.CH = max(4, int(round(cell * 10 / 7)))
        self.GW, self.GH = W // self.CW, H // self.CH
        self.bloom = bloom
        self.unit = min(UNIT_FACTOR * H, 0.15 * W)
        self.cx0, self.cy0 = W * 0.5, H * 0.54

        font_px = max(6, int(round(self.CW * 11 / 7)))
        gfont = make_font(FONT_CANDIDATES, font_px, True)
        word_chars = "spiderlily"
        self.chars = sorted(set("01 " + word_chars + text))
        self.cidx = {c: i for i, c in enumerate(self.chars)}
        self.atlas = build_atlas(self.chars, self.CW, self.CH, gfont)

        rng = np.random.default_rng(5)
        self.text = text
        if set(text) <= set("01") and len(text) <= 2:
            self.bin_mode = True
            self.bits = rng.integers(0, 2, (self.GH, self.GW)).astype(np.int8)
            self.bin_gid = np.array([self.cidx["0"], self.cidx["1"]], np.int16)
            self.tile = None
        else:
            self.bin_mode = False
            tl = np.array([self.cidx[c] for c in text], np.int16)
            yy, xx = np.mgrid[0:self.GH, 0:self.GW]
            self.tile = tl[(xx + yy * 3) % len(tl)]
        self.jit = (0.86 + 0.28 * rng.random((self.GH, self.GW))).astype(np.float32)
        self._rng = rng

        seq = np.array([self.cidx[c] for c in "spiderlily"], np.int16)
        base = (np.arange(NT) // 5)[None, :] + (np.arange(NST) * 3)[:, None]
        g_fil = seq[base % len(seq)]
        g_blob = seq[rng.integers(0, len(seq), (NST, NBLOB))]
        self.stamen_gid = np.concatenate([g_fil] * 5 + [g_blob], 1).reshape(-1).astype(np.int16)

        self.layer = pygame.Surface((W, H)).convert()

    @staticmethod
    def timeline(t):
        return dict(
            stem=ease_out((t - 0.3) / 2.6),
            open=smooth((t - 2.2) / 3.2),
            stam=ease_back((t - 3.6) / 2.2),
        )

    def view(self, t):
        tl = self.timeline(t)
        spin = 1.05 * (1 - ease_out(t / 5.5))
        yaw = -0.22 + 0.32 * math.sin(0.33 * t) + 0.08 * math.sin(0.87 * t + 1.0) + spin
        pitch = math.radians(37) + 0.04 * math.sin(0.5 * t)
        R = rot_x(pitch) @ rot_y(yaw)
        return tl, R

    def to_view(self, P, R, tl):
        pv = P @ R.T
        pv[:, 1] -= STEM_H * (1 - tl["stem"])
        return pv

    def project(self, pv):
        depth = CAM_D - pv[:, 2]
        k = self.unit * CAM_D / depth
        return self.cx0 + pv[:, 0] * k, self.cy0 - pv[:, 1] * k, k, depth

    def render_flower(self, t, tl, R):
        W, H, CW, CH, GW, GH = self.W, self.H, self.CW, self.CH, self.GW, self.GH
        pP, pN, pE, pV = build_petals(t, tl["open"])
        sP, sE = build_stamens(t, tl["stam"])
        stem_P = STEM_P * np.array([1, max(tl["stem"], 1e-3), 1], np.float32)
        P = np.concatenate([pP, sP, stem_P])
        Nn = np.concatenate([pN, np.zeros_like(sP), STEM_N])
        emis = np.concatenate([pE, sE, np.zeros(len(stem_P), np.float32)])
        vein = np.concatenate([pV, np.ones(len(sP), np.float32), np.ones(len(stem_P), np.float32)])
        kind = np.concatenate([np.zeros(len(pP), np.int8), np.ones(len(sP), np.int8),
                               np.full(len(stem_P), 2, np.int8)])
        gid = np.concatenate([np.full(len(pP), -1, np.int16), self.stamen_gid,
                              np.full(len(stem_P), -1, np.int16)])

        base_y = -STEM_H * tl["stem"]
        sway = 0.05 * math.sin(0.7 * t) + 0.02 * math.sin(1.9 * t)
        P[:, 0] += sway * np.clip((P[:, 1] - base_y) / STEM_H, 0, None) ** 2

        pv = self.to_view(P, R, tl)
        Nv = Nn @ R.T
        sx, sy, k, depth = self.project(pv)

        ndotl_signed = Nv @ LIGHT
        ndl = 0.78 * np.maximum(0.0, ndotl_signed) + 0.22 * np.abs(ndotl_signed)
        ndv = np.abs(Nv[:, 2])
        rim = (1 - ndv) ** 2.2
        b = (0.10 + 0.68 * (ndl ** 1.25) + 0.76 * rim) * vein + emis
        m1 = kind == 1
        b[m1] = 0.62 + 0.9 * emis[m1]
        rgb = np.empty((len(P), 3), np.float32)
        m0, m2 = kind == 0, kind == 2
        rgb[m0] = PAL_PETAL(b[m0])
        rgb[m1] = PAL_PETAL(b[m1])
        rgb[m2] = PAL_STEM(b[m2])
        rgb *= np.clip(1.0 + 0.35 * pv[:, 2], 0.55, 1.15)[:, None]

        cx = np.floor(sx / CW).astype(np.int32)
        cy = np.floor(sy / CH).astype(np.int32)
        ok = np.nonzero((cx >= 0) & (cx < GW) & (cy >= 0) & (cy < GH))[0]
        if len(ok) == 0:
            self.layer.fill((0, 0, 0))
            return
        key = cy[ok] * GW + cx[ok]
        order = np.lexsort((depth[ok], key))
        ks = key[order]
        first = np.empty(len(ks), bool)
        first[0] = True
        first[1:] = ks[1:] != ks[:-1]
        sel = ok[order[first]]

        ccx, ccy = cx[sel], cy[sel]
        g = gid[sel]
        if self.bin_mode:
            body = self.bin_gid[self.bits[ccy, ccx]]
        else:
            body = self.tile[ccy, ccx]
        g = np.where(g >= 0, g, body)
        col = np.clip(rgb[sel] * self.jit[ccy, ccx][:, None], 0, 255)

        img = np.zeros((W, H, 3), np.uint8)
        ys = (ccy * CH)[:, None, None] + np.arange(CH)[None, :, None]
        xs = (ccx * CW)[:, None, None] + np.arange(CW)[None, None, :]
        val = self.atlas[g][..., None] * col[:, None, None, :]
        img[xs, ys] = val.astype(np.uint8)
        pygame.surfarray.blit_array(self.layer, img)

        if self.bin_mode:
            self.bits ^= (self._rng.random(self.bits.shape) < 0.010).astype(np.int8)

    def apply_bloom(self, screen, t):
        if self.bloom <= 0:
            return
        W, H = self.W, self.H
        k = self.bloom * (1.0 + 0.07 * math.sin(t * 1.6)) * 0.95
        sm = pygame.transform.smoothscale
        s4 = sm(sm(screen, (W // 2, H // 2)), (W // 4, H // 4))
        s8 = sm(s4, (W // 8, H // 8))
        s16 = sm(s8, (max(2, W // 16), max(2, H // 16)))
        acc = s4.copy()
        v = int(255 * min(1.0, 0.55 * k))
        acc.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
        mid = sm(s8, (W // 4, H // 4))
        v = int(255 * min(1.0, 0.85 * k))
        mid.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
        acc.blit(mid, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        wide = sm(sm(s16, (W // 8, H // 8)), (W // 4, H // 4))
        v = int(255 * min(1.0, 1.15 * k))
        wide.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
        acc.blit(wide, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        screen.blit(sm(acc, (W, H)), (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def draw(self, screen, t):
        tl, R = self.view(t)
        screen.fill((0, 0, 0))
        self.render_flower(t, tl, R)
        screen.blit(self.layer, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        self.apply_bloom(screen, t)

def main():
    ap = argparse.ArgumentParser(description="ASCII spider lily animation")
    ap.add_argument("--size", default="1280x768")
    ap.add_argument("--cell", type=int, default=7)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--text", default="spiderlily ")
    ap.add_argument("--bloom", type=float, default=1.0)
    ap.add_argument("--record", type=float, default=0.0, help="seconds of frames to save")
    ap.add_argument("--shot", default="", help="comma separated times (s) to screenshot, then exit")
    args = ap.parse_args()

    W, H = (int(v) for v in args.size.lower().split("x"))
    pygame.init()
    flags = pygame.FULLSCREEN | pygame.SCALED if args.fullscreen else 0
    screen = pygame.display.set_mode((W, H), flags)
    pygame.display.set_caption("spider lily")
    scene = Scene(W, H, args.cell, args.text, args.bloom)

    if args.shot:
        os.makedirs("lily_shots", exist_ok=True)
        for ts in args.shot.split(","):
            scene.draw(screen, float(ts))
            pygame.image.save(screen, f"lily_shots/shot_{float(ts):04.1f}s.png")
        print("saved to ./lily_shots")
        return

    rec_dir = None
    if args.record > 0:
        rec_dir = "lily_frames"
        os.makedirs(rec_dir, exist_ok=True)
        print("recording -> ./lily_frames  (then: ffmpeg -framerate 30 -i lily_frames/f_%05d.png "
              "-c:v libx264 -pix_fmt yuv420p lily.mp4)")

    clock = pygame.time.Clock()
    t = 0.0
    frame = 0
    paused = False
    running = True
    while running:
        dt = clock.tick(args.fps) / 1000.0
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    t = 0.0
                elif e.key == pygame.K_f:
                    pygame.display.toggle_fullscreen()
                elif e.key == pygame.K_s:
                    pygame.image.save(screen, f"lily_{frame:05d}.png")
        if rec_dir:
            t = frame / 30.0
        elif not paused:
            t += min(dt, 0.05)
        scene.draw(screen, t)
        pygame.display.flip()
        if rec_dir:
            pygame.image.save(screen, f"{rec_dir}/f_{frame:05d}.png")
            if t >= args.record:
                running = False
        frame += 1
    pygame.quit()

if __name__ == "__main__":
    main()
