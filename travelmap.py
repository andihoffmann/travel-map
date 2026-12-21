#!/usr/bin/env python3
"""
travelmap — turn a list of trips into an animated route video.

A plane, cruise ship or car moves along each leg of your journeys over a
satellite map, while a counter adds up the kilometres per mode of transport.

Usage:
    python travelmap.py trips.json out.mp4            # render the video
    python travelmap.py trips.json --stills 5 20 40   # preview frames as PNG
    python travelmap.py trips.json --info             # print the timeline

Run `python setup_data.py` once first to download the map data.
"""
import argparse, json, math, os, subprocess, sys

import numpy as np
import cv2
import cairocffi as cairo

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
PLANE, SHIP, CAR = 'plane', 'ship', 'car'
COL = {PLANE: (1.0, 0.78, 0.30), SHIP: (0.35, 0.85, 1.0), CAR: (1.0, 0.45, 0.35)}
ACCENT = (1.0, 0.78, 0.30)


# =====================================================================
# Geography
# =====================================================================
def merc(lat, lon):
    """Web-Mercator, world = unit square."""
    lat = max(min(lat, 84), -84)
    x = (lon + 180) / 360
    y = (1 - math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) / math.pi) / 2
    return x, y


def haversine(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    d = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(d))


def load_lines(path):
    """Load the [[lon, lat], ...] rings written by setup_data.py, projected and split at the antimeridian."""
    rings = json.load(open(path))
    out = []
    for r in rings:
        a = np.array(r, dtype=np.float64)
        if len(a) < 2 or a[:, 1].max() < -60:      # skip Antarctica
            continue
        jumps = np.where(np.abs(np.diff(a[:, 0])) > 180)[0]
        parts = np.split(a, jumps + 1) if len(jumps) else [a]
        for p in parts:
            if len(p) < 2:
                continue
            lon, lat = p[:, 0], np.clip(p[:, 1], -84, 84)
            x = (lon + 180) / 360
            y = (1 - np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) / np.pi) / 2
            xy = np.stack([x, y], 1)
            out.append((xy, xy.min(0), xy.max(0)))
    return out


def catmull(pts, n=20):
    if len(pts) < 3:
        return [pts[0] + (pts[1] - pts[0]) * t for t in np.linspace(0, 1, n)]
    out, P = [], [pts[0]] + pts + [pts[-1]]
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(pts[-1])
    return out


def build_path(mode, pts):
    """Screen-independent path in Mercator units, its normalised arc length and its length in km."""
    m = [np.array(merc(*p)) for p in pts]
    if mode == PLANE:
        # one curved arc per flight; via-points are ignored for the drawing
        a, b = m[0], m[-1]
        d = b - a
        L = np.hypot(*d)
        nrm = np.array([d[1], -d[0]]) / (L + 1e-12)
        if nrm[1] > 0:
            nrm = -nrm                                   # always bulge towards the north
        c = (a + b) / 2 + nrm * L * 0.22
        path = np.array([(1 - t) ** 2 * a + 2 * (1 - t) * t * c + t * t * b for t in np.linspace(0, 1, 120)])
        km = haversine(pts[0], pts[-1])
    else:
        path = np.array(catmull(m, 20))
        km = sum(haversine(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    seg = np.hypot(*(path[1:] - path[:-1]).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    return path, cum / cum[-1], km


def ease(x):
    x = min(max(x, 0), 1)
    return x * x * (3 - 2 * x)


# =====================================================================
# Trips -> timeline
# =====================================================================
class Trips:
    INTRO, OUTRO = 2.6, 4.5

    def __init__(self, cfg):
        self.cfg = cfg
        st = cfg.get('settings', {})
        self.W, self.H = st.get('width', 1080), st.get('height', 1920)
        self.FPS = st.get('fps', 30)
        self.speed = st.get('speed', 1.0)
        self.font = st.get('font', 'Montserrat')
        self.mapcy = int(self.H * 0.526)
        self.text = cfg.get('text', {})
        self.places = cfg['places']
        self.chapters = cfg['chapters']
        self._build()

    # ---- places -------------------------------------------------------
    def coord(self, p):
        if isinstance(p, str):
            pl = self.places[p]
            return (pl['lat'], pl['lon'])
        return tuple(p)

    def pinned(self, p):
        return isinstance(p, str) and self.places[p].get('pin', True)

    def display(self, key):
        return self.places[key].get('name', key)

    def side(self, key):
        return -1 if self.places[key].get('label', 'right') == 'left' else 1

    # ---- timeline -------------------------------------------------------
    def _build(self):
        self.EV = []
        t = self.INTRO
        for ci, ch in enumerate(self.chapters):
            for li, leg in enumerate(ch['legs']):
                mode = leg['mode']
                pts = [self.coord(leg['from'])] + [tuple(v) for v in leg.get('via', [])] + [self.coord(leg['to'])]
                path, u, km = build_path(mode, pts)
                if mode == PLANE:
                    dur = 1.2 + min(km / 9000, 1.0) * 1.3
                elif mode == SHIP:
                    dur = 1.6 + min(km / 2000, 1.0) * 0.7
                else:
                    dur = 0.95
                cam = 1.4 if li == 0 else 0.5
                self.EV.append(dict(ch=ci, mode=mode, path=path, u=u, km=km, date=leg.get('date', ''),
                                    fa=leg['from'] if self.pinned(leg['from']) else None,
                                    fb=leg['to'] if self.pinned(leg['to']) else None,
                                    t0=t, tm=t + cam, t1=t + cam + dur))
                t += cam + dur
            t += 0.3
        self.TOTAL = t + self.OUTRO
        # one camera per run of same-mode legs in a chapter (each car leg gets its own close-up)
        groups = []
        for e in self.EV:
            if groups and groups[-1][0]['ch'] == e['ch'] and groups[-1][0]['mode'] == e['mode'] and e['mode'] != CAR:
                groups[-1].append(e)
            else:
                groups.append([e])
        for g in groups:
            car = g[0]['mode'] == CAR
            cam = self.bbox_cam([e['path'] for e in g], 0.0075 if car else 0.02, 2.0 if car else 1.55)
            for e in g:
                e['cam'] = cam
        allp = np.concatenate([e['path'] for e in self.EV])
        self.world_cam = self.bbox_cam([allp], 0.1, 1.25)
        # stats
        self.n_flights = sum(1 for e in self.EV if e['mode'] == PLANE)
        runs, prev = 0, None
        for e in self.EV:
            if e['mode'] == SHIP and prev != SHIP:
                runs += 1
            prev = e['mode']
        self.n_cruises = runs

    def bbox_cam(self, paths, minspan, pad=1.55):
        allp = np.concatenate(paths)
        lo, hi = allp.min(0), allp.max(0)
        span = hi - lo
        sx = max(span[0], minspan) * pad
        sy = max(span[1], minspan) * pad
        return (lo + hi) / 2, min(self.W / sx, self.H * 0.65 / sy)

    def camera(self, tt):
        prev = self.world_cam
        for e in self.EV:
            if tt < e['t0']:
                return prev
            if tt < e['tm']:
                k = ease((tt - e['t0']) / (e['tm'] - e['t0']))
                (c0, s0), (c1, s1) = prev, e['cam']
                dist = np.hypot(*(c1 - c0)) * min(s0, s1) / self.W
                ls = math.log(s0) * (1 - k) + math.log(s1) * k
                if dist > 1.2:                          # zoom out a little on long jumps
                    ls -= math.sin(math.pi * k) * min(math.log(dist), 1.6)
                return c0 * (1 - k) + c1 * k, math.exp(ls)
            prev = e['cam']
        k = ease((tt - self.EV[-1]['t1'] - 0.3) / 1.6)
        (c0, s0), (c1, s1) = self.EV[-1]['cam'], self.world_cam
        return c0 * (1 - k) + c1 * k, math.exp(math.log(s0) * (1 - k) + math.log(s1) * k)


# =====================================================================
# Earth background
# =====================================================================
class Earth:
    DEEP = np.array([74, 38, 10], np.float32) / 255      # BGR
    SHALLOW = np.array([150, 120, 40], np.float32) / 255

    def __init__(self, W, H, mapcy):
        self.W, self.H, self.mapcy = W, H, mapcy
        need = ['land.json', 'borders.json', 'earth-blue-marble.jpg', 'earth-topology.png']
        miss = [f for f in need if not os.path.exists(os.path.join(DATA, f))]
        if miss:
            sys.exit(f'Missing map data ({", ".join(miss)}). Run: python setup_data.py')
        self.land = load_lines(os.path.join(DATA, 'land.json'))
        self.borders = load_lines(os.path.join(DATA, 'borders.json'))

        tex = cv2.imread(os.path.join(DATA, 'earth-blue-marble.jpg')).astype(np.float32) / 255
        topo = cv2.imread(os.path.join(DATA, 'earth-topology.png'), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        topo = cv2.resize(topo, (tex.shape[1], tex.shape[0]), interpolation=cv2.INTER_CUBIC)
        gx = cv2.Sobel(topo, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(topo, cv2.CV_32F, 0, 1, ksize=3)
        tex = tex * np.clip(1.0 + (-gx - gy) * 4.2, 0.55, 1.35)[..., None]      # hill shading
        hsv = cv2.cvtColor(np.clip(tex, 0, 1), cv2.COLOR_BGR2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.25, 0, 1)
        hsv[..., 2] = np.clip(hsv[..., 2] * 1.15, 0, 1)
        self.tex = (np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), 0, 1) * 255).astype(np.uint8)
        self.TH, self.TW = self.tex.shape[:2]

        rng = np.random.default_rng(3)

        def tile_noise(n, k):
            a = rng.random((k, k)).astype(np.float32)
            return cv2.resize(np.tile(a, (3, 3)), (3 * n, 3 * n), interpolation=cv2.INTER_CUBIC)[n:2 * n, n:2 * n]
        nz = sum(tile_noise(1024, k) * w for k, w in ((16, 0.5), (48, 0.3), (160, 0.2)))
        self.noise = (nz - nz.mean()) / nz.std()

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        vig = 1 - 0.38 * (((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
        self.vig = np.clip(vig, 0.55, 1)[..., None]

    def _project(self, lines, c, s, closed_only=False):
        W, H, mapcy = self.W, self.H, self.mapcy
        vx0, vy0 = c - np.array([W / 2, mapcy]) / s
        vx1, vy1 = c + np.array([W / 2, H - mapcy]) / s
        dec = 1 if s > 9000 else (2 if s > 4000 else 4)
        out = []
        for xy, lo, hi in lines:
            if hi[0] < vx0 or lo[0] > vx1 or hi[1] < vy0 or lo[1] > vy1:
                continue
            if closed_only and (hi[0] - lo[0]) * s < 1 and (hi[1] - lo[1]) * s < 1:
                continue
            p = xy[::dec] if len(xy) > 40 else xy
            p = ((p - c) * s + np.array([W / 2, mapcy])) * 16     # 4 bits of sub-pixel precision
            out.append(np.clip(p, -2e8, 2e8).astype(np.int32))
        return out

    def render(self, c, s):
        W, H = self.W, self.H
        xs = (np.arange(W, dtype=np.float64) - W / 2) / s + c[0]
        ys = (np.arange(H, dtype=np.float64) - self.mapcy) / s + c[1]
        u = (xs % 1.0) * self.TW
        lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * ys))))
        v = np.clip((90 - lat) / 180 * self.TH, 0, self.TH - 1)
        mx = np.ascontiguousarray(np.broadcast_to(u.astype(np.float32)[None, :], (H, W)))
        my = np.ascontiguousarray(np.broadcast_to(v.astype(np.float32)[:, None], (H, W)))
        img = cv2.remap(self.tex, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP).astype(np.float32) / 255

        polys = self._project(self.land, c, s, closed_only=True)
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, polys, 255, cv2.LINE_AA, shift=4)
        m = mask.astype(np.float32)[..., None] / 255
        km_px = 40075 / s
        small = cv2.resize(mask, (W // 4, H // 4), interpolation=cv2.INTER_AREA)

        # sea: lighter near the coast
        dist = cv2.distanceTransform((small < 128).astype(np.uint8), cv2.DIST_L2, 5) * 4
        k = np.exp(-cv2.resize(dist, (W, H)) * km_px / 60.0)[..., None]
        sea = self.DEEP * (1 - k) + self.SHALLOW * k
        sea = sea * 0.6 + img * 0.4 * (1 - k) + sea * 0.4 * k

        # land: smoother + fine grain + sandy coast when zoomed in close
        land = img
        zw = np.clip((math.log(s) - math.log(3000)) / (math.log(40000) - math.log(3000)), 0, 1)
        if zw > 0.01:
            nu = (xs * 1500.0 % 1.0) * 1024
            nv = (ys * 1500.0 % 1.0) * 1024
            nmx = np.ascontiguousarray(np.broadcast_to(nu.astype(np.float32)[None, :], (H, W)))
            nmy = np.ascontiguousarray(np.broadcast_to(nv.astype(np.float32)[:, None], (H, W)))
            nz = cv2.remap(self.noise, nmx, nmy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None]
            sm = cv2.resize(cv2.GaussianBlur(cv2.resize(land, (W // 4, H // 4), interpolation=cv2.INTER_AREA),
                                             (0, 0), 8), (W, H))
            land = (land * (1 - 0.6 * zw) + sm * 0.6 * zw) * (1 + nz * 0.045 * zw)
            dl = cv2.distanceTransform((small >= 128).astype(np.uint8), cv2.DIST_L2, 5) * 4
            beach = np.exp(-cv2.resize(dl, (W, H)) * km_px / 3.0)[..., None] * 0.45 * zw
            land = land * (1 - beach) + np.array([150, 200, 225], np.float32) / 255 * beach

        out = np.clip((land * m + sea * (1 - m)) * self.vig, 0, 1)
        out8 = (out * 255).astype(np.uint8)
        cv2.polylines(out8, polys, True, (235, 225, 200), 1, cv2.LINE_AA, shift=4)
        bord = out8.copy()
        cv2.polylines(bord, self._project(self.borders, c, s), False, (255, 255, 255), 1, cv2.LINE_AA, shift=4)
        return cv2.addWeighted(out8, 0.7, bord, 0.3, 0)


# =====================================================================
# Vector overlays (cairo)
# =====================================================================
def rrect(cr, x, y, w, h, r):
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    cr.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    cr.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    cr.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    cr.close_path()


def plane_shape(cr):
    cr.new_path()
    cr.move_to(52, 0)
    cr.curve_to(52, -4, 46, -6.5, 38, -6.5)
    for x, y in ((10, -6.5), (-6, -48), (-14, -48), (-4, -6.5), (-34, -6.5), (-44, -20), (-50, -20), (-46, -5),
                 (-50, 0), (-46, 5), (-50, 20), (-44, 20), (-34, 6.5), (-4, 6.5), (-14, 48), (-6, 48), (10, 6.5),
                 (38, 6.5)):
        cr.line_to(x, y)
    cr.curve_to(46, 6.5, 52, 4, 52, 0)
    cr.close_path()


def draw_plane(cr, x, y, ang, sc, alt):
    cr.save(); cr.translate(x + 18 * alt + 6, y + 30 * alt + 8); cr.rotate(ang); cr.scale(sc * 0.95, sc * 0.95)
    plane_shape(cr); cr.set_source_rgba(0, 0, 0, 0.35 - 0.12 * alt); cr.fill(); cr.restore()   # ground shadow
    cr.save(); cr.translate(x, y); cr.rotate(ang); cr.scale(sc, sc)
    plane_shape(cr)
    g = cairo.LinearGradient(0, -48, 0, 48)
    g.add_color_stop_rgb(0, 0.80, 0.82, 0.86); g.add_color_stop_rgb(0.45, 1, 1, 1); g.add_color_stop_rgb(1, 0.70, 0.72, 0.76)
    cr.set_source(g); cr.fill_preserve()
    cr.set_source_rgba(0.25, 0.28, 0.33, 0.8); cr.set_line_width(1.2); cr.stroke()
    for ey in (-22, 22):
        rrect(cr, 4, ey - 3.5, 14, 7, 3); cr.set_source_rgb(0.55, 0.58, 0.63); cr.fill()
    cr.move_to(46, -3); cr.line_to(50, 0); cr.line_to(46, 3); cr.close_path(); cr.set_source_rgb(0.15, 0.2, 0.3); cr.fill()
    cr.rectangle(-48, -1.5, 18, 3); cr.set_source_rgb(0.85, 0.15, 0.2); cr.fill()
    cr.restore()


def hull(cr):
    cr.new_path(); cr.move_to(42, 0); cr.curve_to(34, -10, 24, -12, 14, -12)
    cr.line_to(-40, -12); cr.curve_to(-44, -12, -44, 12, -40, 12); cr.line_to(14, 12)
    cr.curve_to(24, 12, 34, 10, 42, 0); cr.close_path()


def draw_ship(cr, x, y, ang):
    cr.save(); cr.translate(x, y); cr.rotate(ang)
    for i in range(14):                                   # wake
        cr.set_source_rgba(1, 1, 1, 0.28 * (1 - i / 14))
        x0 = -40 - i * 10
        cr.move_to(x0, -6 - i * 2.2); cr.line_to(x0 - 10, -7 - i * 2.4)
        cr.line_to(x0 - 10, 7 + i * 2.4); cr.line_to(x0, 6 + i * 2.2); cr.close_path(); cr.fill()
    cr.save(); cr.translate(4, 5); hull(cr); cr.set_source_rgba(0, 0, 0, 0.35); cr.fill(); cr.restore()
    hull(cr)
    g = cairo.LinearGradient(0, -12, 0, 12)
    g.add_color_stop_rgb(0, 0.82, 0.84, 0.87); g.add_color_stop_rgb(0.5, 1, 1, 1); g.add_color_stop_rgb(1, 0.75, 0.77, 0.8)
    cr.set_source(g); cr.fill_preserve(); cr.set_source_rgba(0.2, 0.22, 0.26, 0.8); cr.set_line_width(1.2); cr.stroke()
    rrect(cr, -30, -7, 52, 14, 4); cr.set_source_rgb(0.88, 0.89, 0.91); cr.fill()
    rrect(cr, -8, -4, 14, 8, 3); cr.set_source_rgb(0.25, 0.7, 0.9); cr.fill()            # pool
    rrect(cr, 12, -5, 8, 10, 2); cr.set_source_rgb(0.15, 0.25, 0.45); cr.fill()           # bridge
    cr.arc(-22, 0, 4.5, 0, 2 * math.pi); cr.set_source_rgb(0.15, 0.25, 0.45); cr.fill()  # funnel
    cr.restore()


def draw_car(cr, x, y, ang):
    cr.save(); cr.translate(x, y); cr.rotate(ang)
    rrect(cr, -20, -11, 44, 24, 8); cr.set_source_rgba(0, 0, 0, 0.4); cr.fill()
    rrect(cr, -22, -12, 44, 24, 8)
    g = cairo.LinearGradient(0, -12, 0, 12)
    g.add_color_stop_rgb(0, 0.75, 0.12, 0.12); g.add_color_stop_rgb(0.5, 0.95, 0.25, 0.22); g.add_color_stop_rgb(1, 0.7, 0.1, 0.1)
    cr.set_source(g); cr.fill()
    rrect(cr, 2, -9, 9, 18, 3); cr.set_source_rgb(0.1, 0.12, 0.16); cr.fill()      # windscreen
    rrect(cr, -16, -8, 6, 16, 2); cr.set_source_rgb(0.1, 0.12, 0.16); cr.fill()    # rear window
    rrect(cr, -9, -10, 10, 20, 2); cr.set_source_rgb(0.2, 0.75, 0.75); cr.fill()   # board on the roof
    for yy in (-8, 8):
        cr.arc(21, yy, 2.2, 0, 2 * math.pi); cr.set_source_rgb(1, 0.97, 0.8); cr.fill()
    cr.restore()


class Renderer:
    def __init__(self, trips):
        self.T = trips
        self.W, self.H = trips.W, trips.H
        self.earth = Earth(self.W, self.H, trips.mapcy)
        self.surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, self.W, self.H)
        assert self.surf.get_stride() == self.W * 4
        self.buf = np.ndarray((self.H, self.W, 4), np.uint8, buffer=self.surf.get_data())
        self.rects = []

    # ---- helpers --------------------------------------------------------
    def to_screen(self, xy, c, s):
        return (xy - c) * s + np.array([self.W / 2, self.T.mapcy])

    def text(self, cr, s, x, y, size, color=(1, 1, 1), bold=True, alpha=1.0):
        cr.select_font_face(self.T.font, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
        cr.set_font_size(size)
        xb, _, tw, _, _, _ = cr.text_extents(s)
        cr.move_to(x - tw / 2 - xb, y); cr.set_source_rgba(*color, alpha); cr.show_text(s)

    def glass(self, cr, x, y, w, h, r, a=1.0):
        rrect(cr, x, y, w, h, r)
        g = cairo.LinearGradient(0, y, 0, y + h)
        g.add_color_stop_rgba(0, 0.08, 0.10, 0.14, 0.78 * a); g.add_color_stop_rgba(1, 0.03, 0.04, 0.07, 0.82 * a)
        cr.set_source(g); cr.fill_preserve()
        cr.set_source_rgba(1, 1, 1, 0.18 * a); cr.set_line_width(2); cr.stroke()

    def km(self, v):
        return f"{int(round(v)):,}".replace(',', self.T.text.get('thousands_sep', ',')) + ' km'

    def trail(self, cr, pts, mode, done):
        if len(pts) < 2:
            return

        def path():
            cr.move_to(*pts[0])
            for p in pts[1:]:
                cr.line_to(*p)
        cr.set_line_cap(cairo.LINE_CAP_ROUND); cr.set_line_join(cairo.LINE_JOIN_ROUND)
        col, a = COL[mode], (0.75 if done else 1.0)
        for w, al in ((22, 0.06), (14, 0.12), (8, 0.25)):                   # glow
            path(); cr.set_source_rgba(*col, al * a); cr.set_line_width(w); cr.stroke()
        path(); cr.set_source_rgba(*col, 0.95 * a); cr.set_line_width(4.5)
        if mode == SHIP:
            cr.set_dash([2, 10]); cr.set_line_width(5)
        cr.stroke(); cr.set_dash([])
        if mode != SHIP:
            path(); cr.set_source_rgba(1, 1, 1, 0.7 * a); cr.set_line_width(1.6); cr.stroke()

    def pin(self, cr, x, y, label, pop, side):
        k = min(pop, 1)
        for r, a in ((22, 0.10), (14, 0.22)):
            cr.arc(x, y, r * k, 0, 2 * math.pi); cr.set_source_rgba(1, 1, 1, a); cr.fill()
        cr.arc(x, y, 8 * k, 0, 2 * math.pi); cr.set_source_rgb(1, 1, 1); cr.fill()
        cr.arc(x, y, 4.5 * k, 0, 2 * math.pi); cr.set_source_rgb(0.95, 0.3, 0.35); cr.fill()
        if not label:
            return
        cr.select_font_face(self.T.font, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); cr.set_font_size(29)
        xb, _, tw, _, _, _ = cr.text_extents(label)
        bw = tw + 30
        bx = x + 20 if side > 0 else x - 20 - bw
        if bx + bw > self.W - 8: bx = x - 20 - bw
        if bx < 8: bx = x + 20
        by = y - 23
        if any(bx < r[2] and bx + bw > r[0] and by < r[3] and by + 46 > r[1] for r in self.rects):
            return                                                        # avoid overlapping labels
        self.rects.append((bx, by, bx + bw, by + 46))
        rrect(cr, bx, by, bw, 46, 12); cr.set_source_rgba(0.05, 0.06, 0.09, 0.72 * k); cr.fill_preserve()
        cr.set_source_rgba(1, 1, 1, 0.25 * k); cr.set_line_width(1.5); cr.stroke()
        cr.move_to(bx + 15 - xb, by + 33); cr.set_source_rgba(1, 1, 1, k); cr.show_text(label)

    def stat_icon(self, cr, mode, x, y):
        if mode == PLANE:
            draw_plane(cr, x, y, -0.6, 0.42, 0)
        elif mode == SHIP:
            cr.save(); cr.translate(x, y); cr.scale(0.75, 0.75); cr.rotate(-0.6)
            hull(cr); cr.set_source_rgb(1, 1, 1); cr.fill()
            rrect(cr, -8, -4, 14, 8, 3); cr.set_source_rgb(0.25, 0.7, 0.9); cr.fill()
            cr.arc(-22, 0, 4.5, 0, 2 * math.pi); cr.set_source_rgb(0.15, 0.25, 0.45); cr.fill()
            cr.restore()
        else:
            draw_car(cr, x, y, -0.6)

    # ---- one frame ------------------------------------------------------
    def frame(self, tt):
        T, W, H, EV = self.T, self.W, self.H, self.T.EV
        txt = T.text
        c, s = T.camera(tt)
        self.surf.flush()
        self.buf[..., :3] = self.earth.render(c, s)
        self.buf[..., 3] = 255
        self.surf.mark_dirty()
        cr = cairo.Context(self.surf)

        # trails
        tot = {PLANE: 0.0, SHIP: 0.0, CAR: 0.0}
        cur, ci, prog = None, None, {}
        for i, e in enumerate(EV):
            if tt < e['tm']:
                if tt >= e['t0']:
                    cur, ci = e, i
                break
            k = min(max((tt - e['tm']) / (e['t1'] - e['tm']), 0), 1)
            if e['mode'] == PLANE:
                k = 0.5 - 0.5 * math.cos(math.pi * k)
            idx = np.searchsorted(e['u'], k)
            self.trail(cr, self.to_screen(e['path'][:max(idx, 1) + 1], c, s), e['mode'], k >= 1)
            tot[e['mode']] += e['km'] * k
            prog[i] = k
            cur, ci = e, i

        # pins (labels only for the current chapter, newest first)
        seen, chp = {}, {}
        for e in EV:
            if tt < e['t0']:
                break
            for nm, pop in ((e['fa'], (tt - e['t0']) / 0.4), (e['fb'], (tt - e['t1']) / 0.4)):
                if nm and pop > 0:
                    seen[nm] = max(seen.get(nm, 0), pop); chp[nm] = e['ch']
        self.rects = []
        for nm, pop in sorted(seen.items(), key=lambda kv: kv[1]):
            xy = self.to_screen(np.array(merc(*T.coord(nm))), c, s)
            show = cur is not None and chp[nm] == cur['ch'] and tt < EV[-1]['t1'] + 0.3
            self.pin(cr, xy[0], xy[1], T.display(nm) if show else None, pop, T.side(nm))

        # vehicle
        if cur is not None and tt <= EV[-1]['t1'] + 0.2:
            k = prog.get(ci, 0)
            i = min(int(np.searchsorted(cur['u'], k)), len(cur['path']) - 2)
            p = self.to_screen(cur['path'][i], c, s)
            q = self.to_screen(cur['path'][i + 1], c, s)
            ang = math.atan2(q[1] - p[1], q[0] - p[0])
            if cur['mode'] == PLANE:
                alt = math.sin(math.pi * k)
                draw_plane(cr, p[0], p[1], ang, 0.85 + 0.35 * alt, alt)
            elif cur['mode'] == SHIP:
                draw_ship(cr, p[0], p[1], ang)
            else:
                draw_car(cr, p[0], p[1], ang)

        # chapter header
        if cur is not None and tt < EV[-1]['t1'] + 0.6:
            ch = T.chapters[cur['ch']]
            first = next(e for e in EV if e['ch'] == cur['ch'])
            a = ease((tt - first['t0']) / 0.5)
            yo = (1 - a) * -50
            self.glass(cr, 60, 90 + yo, W - 120, 220, 34, a)
            self.text(cr, ch['title'].upper(), W / 2, 172 + yo, 58, ACCENT, alpha=a)
            self.text(cr, ch.get('subtitle', ''), W / 2, 230 + yo, 32, bold=False, alpha=a)
            d = cur['date']
            if d:
                cr.select_font_face(T.font, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); cr.set_font_size(30)
                tw = cr.text_extents(d)[2]
                rrect(cr, W / 2 - tw / 2 - 24, 256 + yo, tw + 48, 46, 23); cr.set_source_rgba(1, 1, 1, 0.92 * a); cr.fill()
                self.text(cr, d, W / 2, 289 + yo, 30, (0.08, 0.1, 0.14), alpha=a)

        # intro card
        if tt < T.INTRO + 0.6:
            a = 1 - ease((tt - T.INTRO + 0.4) / 0.8)
            self.glass(cr, 90, 650, W - 180, 400, 40, a)
            self.text(cr, txt.get('intro_line1', 'MY TRAVEL YEAR'), W / 2, 800, 66, alpha=a)
            self.text(cr, txt.get('intro_line2', ''), W / 2, 960, 150, ACCENT, alpha=a)

        # km counter
        self.glass(cr, 60, H - 240, W - 120, 150, 34)
        for mode, x in ((PLANE, W * 0.194), (SHIP, W * 0.5), (CAR, W * 0.806)):
            self.stat_icon(cr, mode, x, H - 190)
            self.text(cr, self.km(tot[mode]), x, H - 122, 34, COL[mode])

        # outro card
        if tt > EV[-1]['t1'] + 0.8:
            a = ease((tt - EV[-1]['t1'] - 0.8) / 0.7)
            total = sum(tot.values())
            self.glass(cr, 90, 560, W - 180, 520, 44, a)
            self.text(cr, txt.get('outro_title', 'BY THE NUMBERS'), W / 2, 670, 56, ACCENT, alpha=a)
            words = txt.get('words', {})
            fw = words.get('flight', ['flight', 'flights'])[T.n_flights != 1]
            cw = words.get('cruise', ['cruise', 'cruises'])[T.n_cruises != 1]
            self.text(cr, txt.get('outro_trips', '{flights} {flights_word} · {cruises} {cruises_word}').format(
                flights=T.n_flights, cruises=T.n_cruises, flights_word=fw, cruises_word=cw), W / 2, 765, 44, alpha=a)
            self.text(cr, self.km(total), W / 2, 905, 100, alpha=a)
            self.text(cr, txt.get('outro_earth', '= {laps}× around the Earth').format(laps=f'{total / 40075:.1f}'),
                      W / 2, 995, 42, (0.8, 0.85, 0.9), bold=False, alpha=a)
        self.surf.flush()
        return self.buf


# =====================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trips', help='trips JSON file (see trips.example.json)')
    ap.add_argument('output', nargs='?', default='travel.mp4', help='output video (default: travel.mp4)')
    ap.add_argument('--stills', nargs='+', type=float, metavar='SEC', help='only write PNG previews at these seconds')
    ap.add_argument('--info', action='store_true', help='print the timeline and exit')
    args = ap.parse_args()

    trips = Trips(json.load(open(args.trips, encoding='utf-8')))
    length = trips.TOTAL / trips.speed
    if args.info:
        for e in trips.EV:
            print(f"{e['t0'] / trips.speed:6.1f}s  {e['mode']:5s}  {e['date']:>10s}  {e['fa'] or '·'} → {e['fb'] or '·'}  "
                  f"({e['km']:.0f} km)")
        print(f'video length: {length:.1f}s, {trips.n_flights} flights, {trips.n_cruises} cruises')
        return

    r = Renderer(trips)
    if args.stills:
        for t in args.stills:
            cv2.imwrite(f'still_{t:05.1f}.png', r.frame(t * trips.speed)[..., :3])
        print('wrote', len(args.stills), 'stills')
        return

    n = int(length * trips.FPS)
    tmp = args.output + '.part.mp4'
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgra',
                           '-s', f'{trips.W}x{trips.H}', '-r', str(trips.FPS), '-i', '-',
                           '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
                           '-movflags', '+faststart', tmp], stdin=subprocess.PIPE)
    for i in range(n):
        ff.stdin.write(r.frame(i / trips.FPS * trips.speed).tobytes())
        if i % trips.FPS == 0:
            print(f'\r{i / n * 100:5.1f} %', end='', flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit('ffmpeg failed')
    os.replace(tmp, args.output)
    print(f'\rdone: {args.output} ({length:.1f}s)')


if __name__ == '__main__':
    main()
