
import argparse
import math
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame


def clamp01(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def ease_out(x):
    x = clamp01(x)
    return 1 - (1 - x) ** 3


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


def smooth_np(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def make_palette(stops):
    xs = np.array([s[0] for s in stops], np.float32)
    cs = np.array([s[1] for s in stops], np.float32)

    def f(b):
        return np.stack([np.interp(b, xs, cs[:, i]) for i in range(3)], -1)

    return f

PAL_BELL = make_palette([
    (0.00, (6, 4, 24)), (0.28, (22, 24, 130)), (0.58, (36, 125, 245)),
    (0.84, (92, 218, 255)), (1.08, (188, 245, 255)), (1.42, (244, 252, 255)),
])
PAL_ARM = make_palette([
    (0.00, (14, 4, 28)), (0.30, (78, 18, 148)), (0.60, (165, 58, 240)),
    (0.88, (235, 138, 255)), (1.28, (252, 232, 255)),
])

UNIT_FACTOR = 0.245
CAM_D = 7.0
LIGHT = normalize(np.array([-0.52, 0.74, 0.44], np.float32))
_rng = np.random.default_rng(19)

NU_BELL, NV_BELL = 96, 132
U_B = np.linspace(0.0, 1.0, NU_BELL, dtype=np.float32)[:, None]
TH_B = np.linspace(0.0, 2 * np.pi, NV_BELL, endpoint=False, dtype=np.float32)[None, :]
_RIBS = (0.54 + 0.56 * np.abs(np.cos(TH_B * 8.0)) ** 1.5).astype(np.float32)
_EMIS_BELL = (
    np.exp(-(U_B / 0.14) ** 2) * 0.42
    + smooth_np(U_B, 0.84, 1.0) * 0.85
    + smooth_np(U_B, 0.45, 0.95) * (np.abs(np.cos(TH_B * 8.0)) ** 3.0) * 0.38
).astype(np.float32)

N_ARMS, NU_ARM, NS_ARM = 4, 140, 18
U_A = np.linspace(0.0, 1.0, NU_ARM, dtype=np.float32)[None, :, None]
S_A = np.linspace(-1.0, 1.0, NS_ARM, dtype=np.float32)[None, None, :]
ARM_AZ = np.radians(np.array([35, 125, 215, 305], np.float32))[:, None, None]
ARM_PH = np.array([0.0, 1.6, 3.2, 4.8], np.float32)[:, None, None]
_ARM_WPROF = (np.clip(np.sin(np.pi * (U_A ** 0.65)), 0.0, None) ** 0.7 + 0.12).astype(np.float32)
_ARM_RUFFLE = np.sin(S_A * np.pi * 2.5).astype(np.float32)

N_TENT, NT_TENT = 24, 150
U_T = np.linspace(0.0, 1.0, NT_TENT, dtype=np.float32)[None, :]
TENT_TH = np.linspace(0.0, 2 * np.pi, N_TENT, endpoint=False, dtype=np.float32)[:, None]
TENT_LEN = _rng.uniform(1.85, 2.75, (N_TENT, 1)).astype(np.float32)
TENT_PH = _rng.uniform(0.0, 6.28, (N_TENT, 1)).astype(np.float32)
TENT_RAD_OFF = _rng.uniform(0.86, 0.96, (N_TENT, 1)).astype(np.float32)


def build_jellyfish(t, rise):
    swim_phase = t * 2.15
    pulse = 0.55 * math.sin(swim_phase) + 0.22 * math.sin(2.0 * swim_phase - 0.6)
    contract = pulse * rise
    bob_y = -0.14 * math.cos(swim_phase) * rise

    rim_squeeze = 1.0 - 0.22 * contract * (U_B ** 1.35)
    scallop = 1.0 + 0.045 * (U_B ** 2.2) * np.cos(TH_B * 16.0)
    sin_b = np.maximum(0.0, np.sin(U_B * math.pi * 0.54)) ** 0.82
    cos_b = np.maximum(0.0, np.cos(U_B * math.pi * 0.54)) ** 0.92

    r_bell = 1.32 * sin_b * rim_squeeze * scallop
    dome_h = 1.18 * (1.0 + 0.16 * contract)
    y_bell = (
        0.72
        + bob_y
        + dome_h * (cos_b - 0.42)
        - 0.06 * (U_B ** 3) * np.cos(TH_B * 16.0)
    )

    x_bell = r_bell * np.cos(TH_B)
    z_bell = r_bell * np.sin(TH_B)
    P_bell = np.stack(
        np.broadcast_arrays(x_bell, y_bell, z_bell),
        axis=-1,
    ).astype(np.float32)

    dPu = np.gradient(P_bell, axis=0)
    dPv = np.gradient(P_bell, axis=1)
    N_bell = normalize(np.cross(dPv, dPu))

    arm_lag = swim_phase - 2.6 * U_A
    sway_x = 0.18 * (U_A ** 1.3) * np.sin(arm_lag * 0.8 + ARM_PH)
    sway_z = 0.18 * (U_A ** 1.3) * np.cos(arm_lag * 0.7 + ARM_PH)

    r_arm_c = 0.24 * (U_A ** 0.75) * (1.0 - 0.12 * contract)
    twist_ang = ARM_AZ + 2.4 * U_A + 0.25 * np.sin(arm_lag + ARM_PH)
    cx_a = r_arm_c * np.cos(twist_ang) + sway_x
    cz_a = r_arm_c * np.sin(twist_ang) + sway_z
    cy_a = 0.34 + bob_y - 2.15 * U_A

    w_arm = 0.26 * _ARM_WPROF
    frill = 0.055 * (np.abs(S_A) ** 1.4) * np.sin(18.0 * U_A - 2.4 * t + ARM_PH)
    rad_dir_x = np.cos(twist_ang)
    rad_dir_z = np.sin(twist_ang)
    tan_dir_x = -np.sin(twist_ang)
    tan_dir_z = np.cos(twist_ang)

    x_arm = cx_a + tan_dir_x * (S_A * w_arm) + rad_dir_x * (frill + 0.03 * _ARM_RUFFLE)
    z_arm = cz_a + tan_dir_z * (S_A * w_arm) + rad_dir_z * (frill + 0.03 * _ARM_RUFFLE)
    y_arm = cy_a + 0.025 * _ARM_RUFFLE * (U_A ** 0.6)
    P_arm = np.stack(
        np.broadcast_arrays(x_arm, y_arm, z_arm),
        axis=-1,
    ).astype(np.float32)

    dAu = np.gradient(P_arm, axis=1)
    dAs = np.gradient(P_arm, axis=2)
    N_arm = normalize(np.cross(dAu, dAs))
    arm_emis = (
        np.exp(-(U_A / 0.15) ** 2) * 0.45
        + smooth_np(np.abs(S_A), 0.72, 1.0) * 0.55
        + smooth_np(U_A, 0.85, 1.0) * 0.45
    ).astype(np.float32)
    arm_emis = np.broadcast_to(arm_emis, (N_ARMS, NU_ARM, NS_ARM))

    rim_r_base = 1.32 * (max(0.0, math.sin(math.pi * 0.54)) ** 0.82) * (1.0 - 0.22 * contract)
    rim_y_base = 0.72 + bob_y + dome_h * (max(0.0, math.cos(math.pi * 0.54)) ** 0.92 - 0.42)

    tent_lag = swim_phase - 3.2 * U_T
    r_tent = rim_r_base * TENT_RAD_OFF * (1.0 - 0.18 * (U_T ** 0.85)) + 0.08 * (U_T ** 1.2) * np.sin(tent_lag + TENT_PH)
    ang_t = TENT_TH + 0.14 * (U_T ** 1.3) * np.sin(0.85 * t + TENT_PH)
    tx = r_tent * np.cos(ang_t) + 0.16 * (U_T ** 1.5) * math.sin(t * 0.65)
    tz = r_tent * np.sin(ang_t) + 0.16 * (U_T ** 1.5) * math.cos(t * 0.55)
    ty = rim_y_base - TENT_LEN * U_T * (0.45 + 0.55 * rise)

    spine = np.stack(
        np.broadcast_arrays(tx, ty, tz),
        axis=-1,
    ).astype(np.float32)
    strands = np.concatenate(
        [
            spine,
            spine + np.array([0.022, 0.0, 0.0], np.float32),
            spine + np.array([0.0, 0.0, 0.022], np.float32),
        ],
        axis=1,
    )
    tent_emis = np.broadcast_to((0.25 + 0.75 * (1.0 - U_T) ** 1.4).astype(np.float32), (N_TENT, NT_TENT))
    tent_emis = np.concatenate([tent_emis] * 3, axis=1)

    return (
        P_bell.reshape(-1, 3),
        N_bell.reshape(-1, 3),
        np.broadcast_to(_EMIS_BELL, (NU_BELL, NV_BELL)).reshape(-1),
        np.broadcast_to(_RIBS, (NU_BELL, NV_BELL)).reshape(-1),
        P_arm.reshape(-1, 3),
        N_arm.reshape(-1, 3),
        arm_emis.reshape(-1),
        strands.reshape(-1, 3),
        tent_emis.reshape(-1),
    )


def make_font(names, size, bold):
    for n in names:
        path = pygame.font.match_font(n, bold=bold)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, int(size * 1.3))

FONT_CANDIDATES = [
    "consolas", "menlo", "dejavusansmono", "couriernew",
    "lucidaconsole", "liberationmono", "monospace", "courier",
]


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
        atlas[i, y0:y1, x0:x1] = arr[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
    atlas = np.clip(atlas * 1.35, 0, 1) ** 0.8
    return atlas


class Scene:
    def __init__(self, W, H, cell, text, bloom):
        self.W, self.H = W, H
        self.CW = max(3, int(cell))
        self.CH = max(4, int(round(cell * 10 / 7)))
        self.GW, self.GH = W // self.CW, H // self.CH
        self.bloom = bloom
        self.unit = min(UNIT_FACTOR * H, 0.15 * W)
        self.cx0, self.cy0 = W * 0.5, H * 0.45

        font_px = max(6, int(round(self.CW * 11 / 7)))
        gfont = make_font(FONT_CANDIDATES, font_px, True)
        word_chars = "jellyfish"
        self.chars = sorted(set("01 " + word_chars + text))
        self.cidx = {c: i for i, c in enumerate(self.chars)}
        self.atlas = build_atlas(self.chars, self.CW, self.CH, gfont)

        rng = np.random.default_rng(7)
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

        seq = np.array([self.cidx[c] for c in "jellyfish"], np.int16)
        base = (np.arange(NT_TENT) // 4)[None, :] + (np.arange(N_TENT) * 2)[:, None]
        g_fil = seq[base % len(seq)]
        self.tent_gid = np.concatenate([g_fil] * 3, axis=1).reshape(-1).astype(np.int16)

        self.layer = pygame.Surface((W, H)).convert()

    @staticmethod
    def timeline(t):
        return dict(rise=ease_out(t / 3.2))

    def view(self, t):
        tl = self.timeline(t)
        yaw = 0.35 * math.sin(0.32 * t) + 0.12 * math.cos(0.75 * t)
        pitch = math.radians(-18) + 0.08 * math.sin(0.45 * t)
        roll = math.radians(11) + 0.05 * math.sin(0.38 * t + 0.8)
        R = rot_z(roll) @ rot_x(pitch) @ rot_y(yaw)
        return tl, R

    def to_view(self, P, R, tl):
        pv = P @ R.T
        pv[:, 1] -= 2.4 * (1.0 - tl["rise"])
        return pv

    def project(self, pv):
        depth = CAM_D - pv[:, 2]
        k = self.unit * CAM_D / depth
        return self.cx0 + pv[:, 0] * k, self.cy0 - pv[:, 1] * k, depth

    def render_jellyfish(self, t, tl, R):
        W, H, CW, CH, GW, GH = self.W, self.H, self.CW, self.CH, self.GW, self.GH
        bP, bN, bE, bR, aP, aN, aE, tP, tE = build_jellyfish(t, tl["rise"])

        P = np.concatenate([bP, aP, tP], axis=0)
        Nn = np.concatenate([bN, aN, np.zeros_like(tP)], axis=0)
        emis = np.concatenate([bE, aE, tE], axis=0)
        ribs = np.concatenate([bR, np.ones(len(aP), np.float32), np.ones(len(tP), np.float32)], axis=0)
        kind = np.concatenate([
            np.zeros(len(bP), np.int8),
            np.ones(len(aP), np.int8),
            np.full(len(tP), 2, np.int8),
        ])
        gid = np.concatenate([
            np.full(len(bP), -1, np.int16),
            np.full(len(aP), -1, np.int16),
            self.tent_gid,
        ])

        pv = self.to_view(P, R, tl)
        Nv = Nn @ R.T
        sx, sy, depth = self.project(pv)

        ndotl = Nv @ LIGHT
        ndl = 0.76 * np.maximum(0.0, ndotl) + 0.24 * np.abs(ndotl)
        ndv = np.abs(Nv[:, 2])
        rim = (1.0 - ndv) ** 2.2

        b = (0.10 + 0.65 * (ndl ** 1.2) + 0.85 * rim) * ribs + emis
        m1 = kind == 1
        b[m1] = 0.14 + 0.62 * (ndl[m1] ** 1.2) + 0.72 * rim[m1] + emis[m1]
        m2 = kind == 2
        b[m2] = 0.35 + 0.85 * emis[m2]

        rgb = np.empty((len(P), 3), np.float32)
        m0 = kind == 0
        rgb[m0] = PAL_BELL(b[m0])
        rgb[m1] = PAL_ARM(b[m1])
        rgb[m2] = PAL_BELL(b[m2])
        rgb *= np.clip(1.0 + 0.34 * pv[:, 2], 0.52, 1.16)[:, None]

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
        k = self.bloom * (1.0 + 0.07 * math.sin(t * 1.6)) * 0.98
        sm = pygame.transform.smoothscale
        s4 = sm(sm(screen, (W // 2, H // 2)), (W // 4, H // 4))
        s8 = sm(s4, (W // 8, H // 8))
        s16 = sm(s8, (max(2, W // 16), max(2, H // 16)))

        acc = s4.copy()
        v = int(255 * min(1.0, 0.58 * k))
        acc.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)

        mid = sm(s8, (W // 4, H // 4))
        v = int(255 * min(1.0, 0.88 * k))
        mid.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
        acc.blit(mid, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        wide = sm(sm(s16, (W // 8, H // 8)), (W // 4, H // 4))
        v = int(255 * min(1.0, 1.18 * k))
        wide.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
        acc.blit(wide, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        screen.blit(sm(acc, (W, H)), (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def draw(self, screen, t):
        tl, R = self.view(t)
        screen.fill((0, 0, 0))
        self.render_jellyfish(t, tl, R)
        screen.blit(self.layer, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        self.apply_bloom(screen, t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="1280x768")
    ap.add_argument("--cell", type=int, default=7)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--text", default="jellyfish ")
    ap.add_argument("--bloom", type=float, default=1.0)
    ap.add_argument("--record", type=float, default=0.0)
    ap.add_argument("--shot", default="")
    args = ap.parse_args()

    W, H = (int(v) for v in args.size.lower().split("x"))
    pygame.init()
    flags = pygame.FULLSCREEN | pygame.SCALED if args.fullscreen else 0
    screen = pygame.display.set_mode((W, H), flags)
    scene = Scene(W, H, args.cell, args.text, args.bloom)

    if args.shot:
        os.makedirs("jelly_shots", exist_ok=True)
        for ts in args.shot.split(","):
            scene.draw(screen, float(ts))
            pygame.image.save(screen, f"jelly_shots/shot_{float(ts):04.1f}s.png")
        print("screenshots saved")
        return

    rec_dir = None
    if args.record > 0:
        rec_dir = "jelly_frames"
        os.makedirs(rec_dir, exist_ok=True)
        print("recording frames")

    clock = pygame.time.Clock()
    t, frame, paused, running = 0.0, 0, False, True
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
                    pygame.image.save(screen, f"jellyfish_{frame:05d}.png")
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
