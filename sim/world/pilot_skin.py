"""The pilot's skin from the photos that pilot_face.py has fitted his head to:

    python pilot_skin.py <folder with his photos>

Each photo is laid on the model's picture of a face (UV), its light taken out by what an even sky and sun would make of the head's shape, and all are put
together: the broad tones of those in soft light, the fine ones of whichever shows a place best. His brows and what is round his eyes come from nine photos at
once, through his glasses. Then only what must be is changed: gaps, the neck, the inside of the lips, the shadows of the rims; each step was measured by how
well a face recognizer still knows him, as it is easy to smooth away what makes him himself.

Writes out/pilot-skin.avif (color), pilot-skin-shape.avif (slopes of pores and stubble, and roughness), pilot-cloth.avif (the clothes' folds, from MakeHuman's),
and adds to out/pilot-head.npz where his hair grows."""
import io, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from layers import OUT, RAW
from pilot_face import HEAD, fitted, normals, on_picture, raster
from pilot_hair import rims, step

SIDE = 2048
UNIT = SIDE / 480  # Places on the picture are given below as if it were 480 wide, from its upper left
SKIN = np.array([0.59, 0.385, 0.285], np.float32)  # Its mean albedo, linear (judged beside the photos): these do not say how much light fell on him
# How much each photo gives of the broad tones, and of the fine ones: 113, 63, 76 and 112 have soft light, and in 113 his lips are closed; 109, 92 and 16 are the sharpest
WORTH = {"113": 3, "63": 1.6, "76": 1.6, "112": 1.3, "92": 0.7, "109": 0.5, "77": 0.15, "7": 0.3, "28": 0.5, "29": 0.4, "16": 1.2, "86": 0.9}
SHARP = {"113": 0.25, "63": 0.3, "76": 0.5, "112": 1.0, "92": 1.6, "109": 2.0, "77": 0.2, "7": 0.5, "28": 1.0, "29": 1.0, "16": 1.6, "86": 0.9}
THROUGH = ("113", "63", "76", "112", "92", "109", "7", "28", "29")  # Those that show his eyes through his glasses
Y, X = np.mgrid[:SIDE, :SIDE] / UNIT


def blurred(a, width):
    return cv2.GaussianBlur(np.asarray(a, np.float32), (0, 0), width)


def light(c):
    return c @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def area(corners, soft=6.0):
    m = np.zeros((SIDE, SIDE), np.uint8)
    cv2.fillPoly(m, [(np.array(corners) * UNIT).astype(np.int32)], 255)
    return blurred(m / 255, soft * UNIT / 2) if soft else m / np.float32(255)


def both(corners, soft):
    """The same on his other side too."""
    return np.minimum(area(corners, soft) + area([(480 - x, y) for x, y in corners], soft), 1)


LENSES = area([(108, 80), (212, 82), (222, 104), (245, 104), (258, 82), (368, 80), (374, 104), (440, 104), (440, 153), (388, 153), (372, 190), (345, 208), (300, 206), (262, 160), (250, 138), (222, 138), (208, 162), (170, 206),
               (135, 208), (108, 190), (92, 153), (30, 153), (30, 104), (106, 104)], 5)  # And the arms
LENSES = np.maximum(LENSES, blurred(cv2.dilate((LENSES > 0.3).astype(np.float32), np.ones((int(9 * UNIT),) * 2)), 1.5 * UNIT))
BEARD = area([(95, 250), (150, 222), (178, 205), (292, 205), (325, 222), (385, 250), (395, 330), (340, 400), (140, 400), (85, 330)], 30)
MOUTH = [(185, 262), (205, 246), (240, 240), (272, 246), (296, 262), (286, 290), (240, 306), (196, 290)]
LIPS = area(MOUTH, 5)


def filled(a, w):
    """What has no weight gets the colors that lie round it, coarser the farther."""
    colors, weights = [a * w[..., None]], [w.astype(np.float32)]
    while colors[-1].shape[0] > 4:
        for rows in (colors, weights):
            rows.append(cv2.resize(rows[-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    u = colors[-1] / np.maximum(weights[-1], 1e-6)[..., None]
    for c, w in zip(colors[-2::-1], weights[-2::-1]):
        u, t = cv2.resize(u, c.shape[1::-1], interpolation=cv2.INTER_LINEAR), np.clip(w * 4, 0, 1)[..., None]
        u = t * c / np.maximum(w, 1e-6)[..., None] + (1 - t) * u
    return u


def melted(pictures, levels=6, fine=3):
    """Pictures and their weights, blended band by band (Burt and Adelson): broad tones over a wide seam, fine ones over a narrow one, and by weights of their own."""
    sums, weights = [0] * (levels + 1), [0] * (levels + 1)
    for a, broad, sharp in pictures:
        for k in range(levels + 1):
            smaller, w = cv2.pyrDown(a) if k < levels else None, sharp if k < fine else broad
            sums[k] = sums[k] + (a if smaller is None else a - cv2.pyrUp(smaller, dstsize=a.shape[1::-1])) * w[..., None]
            weights[k] = weights[k] + w[..., None]
            if k < levels:
                a, broad, sharp = smaller, cv2.pyrDown(broad), cv2.pyrDown(sharp)
    out = sums[-1] / np.maximum(weights[-1], 1e-6)
    for s, w in zip(sums[-2::-1], weights[-2::-1]):
        out = cv2.pyrUp(out, dstsize=s.shape[1::-1]) + s / np.maximum(w, 1e-6)
    return np.maximum(out, 0)


class Sheet:
    """The face's picture: which place of the head lies at each of its pixels."""

    def __init__(self, model):
        face = model.of("M_Face")
        flat = np.c_[model.uv[:, 0] * SIDE, (1 - model.uv[:, 1]) * SIDE, np.ones(len(model.uv))]
        which, where, _ = raster(flat, model.spots[face], SIDE, SIDE)
        self.on = which >= 0
        self.tri, self.shares = model.tri[face][which[self.on]], where[self.on][..., None]
        self.y, self.x = (a[self.on] for a in (Y, X))

    def at(self, a):
        return (a[self.tri] * self.shares).sum(1)

    def picture(self, v):
        a = np.zeros((SIDE, SIDE) + v.shape[1:], np.float32)
        a[self.on] = v
        return a


def laid(model, sheet, picture, camera, person, stand):
    """A photo's colors (linear) on the sheet, how well it shows each place (0 to 1), and the normals there."""
    a = picture.astype(np.float32) / 255
    a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    p, x = on_picture(model.face(person, stand["e"]), stand, camera)
    h, w = a.shape[:2]
    size = min(1, 1000 / w)
    _, _, far = raster(p * (size, size, 1), model.skin, int(h * size), int(w * size))
    at, n, place = sheet.at(p), sheet.at(normals(x, model.skin)), sheet.at(x)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    square = -(n * place).sum(1) / np.linalg.norm(place, axis=1)
    q = np.clip(np.round(at[:, :2] * size - 0.5).astype(int), 0, (int(w * size) - 1, int(h * size) - 1))
    shown = (at[:, 0] > 3) & (at[:, 1] > 3) & (at[:, 0] < w - 3) & (at[:, 1] < h - 3) & (far[q[:, 1], q[:, 0]] > at[:, 2] - 0.25)
    at = at.astype(np.float32)
    color = np.concatenate([cv2.remap(a, at[i : i + 30000, :1] - 0.5, at[i : i + 30000, 1:2] - 0.5, cv2.INTER_CUBIC) for i in range(0, len(at), 30000)]).reshape(-1, 3)
    return color, np.where(shown, np.clip(square, 0, 1), 0).astype(np.float32), n.astype(np.float32)


def framed(model, sheet, picture, camera, person, stand, head):
    """What his glasses' rims hide of the sheet on this photo (0 to 1)."""
    v = model.face(person, stand["e"])
    bone = np.where((model.mean[:HEAD, 1] > -0.5) & (model.mean[:HEAD, 2] > 4))[0]  # What no expression moves much
    move = np.linalg.lstsq(np.c_[head[bone], np.ones(len(bone))], v[bone], rcond=None)[0]
    mask = np.zeros(picture.shape[:2], np.uint8)
    width = max(int(0.42 * stand["f"] / stand["t"][2]), 3)  # 4 mm
    line = lambda q, closed: cv2.polylines(mask, [np.round(on_picture(np.c_[q, np.ones(len(q))] @ move, stand, camera)[0][:, :2] * 8).astype(np.int32)], closed, 255, width, cv2.LINE_AA, 3)
    both_ = rims()
    for s, q in zip((-1, 1), both_):
        line(q, True)
        line(np.array([[s * 0.0553, 0.027, 0.0015], [s * 0.065, 0.023, 0.002], [s * 0.074, -0.03, 0.006]]), False)
    line(np.array([[-0.0092, 0.031, 0.0022], [0, 0.033, 0.0046], [0.0092, 0.031, 0.0022]]), False)
    at = on_picture(v, stand, camera)[0]
    q = np.clip(np.round(sheet.at(at)[:, :2] - 0.5).astype(int), 0, (mask.shape[1] - 1, mask.shape[0] - 1))
    return mask[q[:, 1], q[:, 0]] / np.float32(255)


# His brows, by the photos: the middle line of each from its inner end outward, half its breadth, and which way its hairs grow there [degrees from outward up]
BROW = np.array([(222, 102.1, 3.6, 62), (215, 100.2, 5.2, 46), (204, 97.2, 5.9, 26), (190, 94.4, 6.0, 13), (173, 91.8, 5.6, 5), (156, 90.4, 4.9, -4), (141, 92.0, 4.0, -13), (127, 96.2, 2.8, -24), (112, 102.2, 1.4, -30)], float)


def about_his_brows(more):
    """The area of both of them, and by `more` round them."""
    out = np.zeros((SIDE, SIDE), np.float32)
    for x, y, r, _ in BROW:
        for s in (-1, 1):
            cv2.circle(out, (int((240 + s * (240 - x)) * UNIT), int(y * UNIT)), int((r + more) * UNIT), 1, -1)
    return blurred(cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((61, 61))), 1.5 * UNIT)


def through_his_lenses(sheet, photos):
    """His brows and what is round his eyes, from all photos at once: the median of those on which no rim hides a place, which leaves out what the lenses mirror. And where that is."""
    i = np.where(LENSES[sheet.on] > 0.02)[0]
    all_, tone, much = [], 0, 1e-6
    for q in photos.values():
        if "rims" not in q:
            continue
        seen = np.clip((q["seen"] - 0.25) / 0.3, 0, 1) * (1 - np.clip(3 * q["rims"], 0, 1))
        skin, seen = sheet.picture(q["skin"]), sheet.picture(seen)
        low = np.maximum(light(blurred(skin * seen[..., None], 60)) / np.maximum(blurred(seen, 60), 0.02), 0.05)
        for way in (1, -1):  # And his other side the other way round: what is left of a rim then lies elsewhere
            c, w, l = (x[:, ::way][sheet.on][i] for x in (skin, seen, low))
            all_.append(np.where(w[:, None] > 0.5, c / l[:, None], np.nan))
            tone, much = tone + l * w, much + w
    all_ = np.array(all_)
    count = np.isfinite(all_[..., 0]).sum(0)
    with np.errstate(all="ignore"):
        order = np.argsort(np.where(np.isfinite(all_[..., 0]), light(np.nan_to_num(all_)), np.inf), 0)
    a = np.zeros((len(i), 3), np.float32)  # By how light they are the middle three
    which = 0.5 - 0.36 * about_his_brows(1.5)[sheet.on][i]  # Of his brows a darker one: the lenses only ever make them lighter
    for k in (-1, 0, 1):
        pick = np.clip(np.round((count - 1) * which).astype(int) + k * (count > 3), 0, np.maximum(count - 1, 0))
        a += np.nan_to_num(all_[order[pick, np.arange(len(i))], np.arange(len(i))]) / 3
    color, weight = np.zeros((len(sheet.y), 3), np.float32), np.zeros(len(sheet.y), np.float32)
    color[i], weight[i] = a * (tone / much)[:, None], np.clip((count - 1.5) / 2, 0, 1)
    color, weight = sheet.picture(color), sheet.picture(weight)
    return blurred(color * weight[..., None], 2) / np.maximum(blurred(weight, 2), 0.05)[..., None], weight * LENSES


def harmonics(n):
    x, y, z = n.T
    return np.c_[np.ones_like(x), x, y, z, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y]


def unlit(sheet, photos):
    """Divides the light out of each photo: skin of one tone under light from all around, of nine numbers a color, fitted where there is nothing but skin."""
    beard, lips = BEARD[sheet.on], LIPS[sheet.on]
    guess = np.array([0.60, 0.38, 0.285]) * (1 - 0.35 * beard[:, None] * np.array([1.1, 0.95, 0.85]))
    for name, q in photos.items():
        q["w"] = np.clip((q["seen"] - 0.2) / 0.5, 0, 1) ** 1.5 * (1 if name == "77" else 1 - LENSES[sheet.on]) * (1 - np.clip(3 * q.get("rims", 0), 0, 1))
    for _ in range(3):
        total, weight = 0, 0
        for q in photos.values():
            l = light(q["color"])
            plain = (q["w"] > 0.25) & (lips < 0.05)
            some = plain & (beard < 0.3)
            middle = np.median(l[some if some.sum() > 1000 else plain])
            i = np.where(plain & (l > 0.35 * middle) & (l < 2.2 * middle))[0][::17]
            basis, numbers = harmonics(q["n"][i]), []
            for c in range(3):
                b, t, w = basis * guess[i, c : c + 1], q["color"][i, c], np.ones(len(i))
                little = np.diag([0, 0.2, 0.2, 0.2, 1, 1, 1, 1, 1.0]) * len(i) * 0.01 * (guess[i, c] ** 2).mean()
                for _ in range(6):
                    x = np.linalg.solve((b * w[:, None]).T @ b + little, (b * w[:, None]).T @ t)
                    w = 1 / (1 + (np.abs(b @ x - t) / t.mean() / 0.12) ** 2)
                numbers.append(x)
            numbers = np.array(numbers).T
            q["skin"] = np.clip(q["color"] / np.maximum(harmonics(q["n"]) @ numbers, 0.25 * np.median(basis @ numbers, 0)), 0, 1.2).astype(np.float32)
            total, weight = total + q["skin"] * q["w"][:, None], weight + q["w"][:, None]
        mean, w = sheet.picture(total / np.maximum(weight, 1e-4)), sheet.picture(np.minimum(weight, 1))[..., 0] * (1 - LIPS) * (1 - 0.7 * LENSES)
        broad = blurred(mean * w[..., None], 40) / np.maximum(blurred(w, 40), 1e-4)[..., None]
        guess = 0.5 * guess + 0.5 * broad[sheet.on]
        guess *= np.array([0.60, 0.38, 0.285]) / np.median(guess[beard < 0.1], 0)


def together(sheet, photos):
    """One picture of all, and where it has any."""
    y, x = sheet.y, sheet.x
    for name, q in photos.items():  # Below the chin no cloth and no neighbors
        a = blurred(sheet.picture(q["skin"]), 7)[sheet.on] / np.maximum(blurred(sheet.on, 7)[sheet.on], 0.05)[:, None] + 1e-4
        red, green, l = a[:, 0] / a[:, 1], a[:, 1] / a[:, 2], light(a)
        skin = (red > 0.98) & (red < 2.15) & (green > 0.96) & (green < 2.4) & (l > 0.06) & (l < 0.72) | (y <= 322)
        w = q["w"] * np.where(y > 300, cv2.erode(sheet.picture(skin.astype(np.float32)), np.ones((25, 25)))[sheet.on], 1)
        if name not in ("28", "29", "16", "86"):
            w = w * np.clip((358 - y) / 10, 0, 1)
        if name in ("113", "112", "76", "63"):
            w = w * ~((y > 322) & (x < 230))
        if name == "77":  # For his eyes: his laugh is at its widest there
            w = w * np.clip((232 - y) / 20, 0.03, 1)
        if name in ("16", "86", "28", "29"):
            w = w * np.clip(((385 if name == "86" else 372) - y) / 12, 0, 1)
        if name in ("16", "29", "28"):
            w = w * (1 - np.clip((y - 325) / 12, 0, 1) * np.clip((x - 150) / 25, 0, 1))
        q["w"] = w
    sheets = [(sheet.picture(q["skin"]), sheet.picture(q["w"]), WORTH[n], SHARP[n]) for n, q in photos.items()]
    a, w = next((sheet.picture(q["skin"]), sheet.picture(q["w"])) for n, q in photos.items() if n == "77")
    sheets.append((a[:, ::-1].copy(), w[:, ::-1] * LENSES * 0.9 * np.clip((np.arange(SIDE) / SIDE - 0.535) / 0.03, 0, 1), WORTH["77"], SHARP["77"]))
    sheets.append((*through_his_lenses(sheet, photos), 3, 3))
    for i, (a, w, *worth) in enumerate(sheets):
        shown = cv2.erode((w > 0.02).astype(np.uint8), np.ones((15, 15)))
        sheets[i] = a, w * blurred(shown, 6) * shown, *worth
    weight = sum(w * b for _, w, b, _ in sheets)
    mean = filled(sum(a * (w * b)[..., None] for a, w, b, _ in sheets) / np.maximum(weight, 1e-5)[..., None], np.clip(weight * 8, 0, 1))
    broad, best = blurred(mean, 60), sum((w * c) ** 5 for _, w, _, c in sheets)
    bands = []
    for a, w, b, c in sheets:
        t = np.clip(w * 10, 0, 1)[..., None]
        f = a * t + mean * (1 - t)
        f = f * (1 + (np.clip(broad / np.maximum(blurred(f, 60), 1e-3), 0.6, 1.6) - 1) * 0.8)
        bands.append((f.astype(np.float32), (w * b / np.maximum(weight, 1e-5)).astype(np.float32), ((w * c) ** 5 / np.maximum(best, 1e-12)).astype(np.float32)))
    return melted(bands), np.clip(weight * 4, 0, 1)




def brows_and_lids(a, lids):
    """Draws his brows hair by hair where the photos have them, and the dark edge of the upper lids at the roots of the lashes."""
    rng, fine = np.random.default_rng(8), 2
    near = np.zeros((SIDE, SIDE), np.float32)
    t = np.linspace(0, len(BROW) - 1, 60)
    course = np.stack([np.interp(t, np.arange(len(BROW)), BROW[:, k]) for k in range(4)], 1)
    hairs = np.zeros((SIDE * fine // 3, SIDE * fine), np.uint8)
    for s, up in ((-1, 0.0), (1, -0.8)):  # His left one is a little higher
        x = lambda v: 240 + s * (240 - v)
        for cx, cy, r, _ in course:
            if cx > 220 or cx < 118:
                continue
            cv2.ellipse(near, (int(x(cx) * UNIT), int((cy + up) * UNIT)), (int(4 * UNIT), int(r * 0.85 * UNIT)), 0, 0, 360, 1, -1)
        for _ in range(2300):
            k = rng.uniform(0, 1) ** 0.92 * 59
            cx, cy, r, way = course[int(k)]
            ends = np.clip(0.30 + k / 9, 0, 1) * np.clip(0.35 + (59 - k) / 14, 0, 1)  # It begins and ends thin
            at = np.clip(rng.normal(0, 0.44), -1.0, 1.0)
            way = np.radians(way + rng.normal(0, 6) - 15 * at * (0.3 + 0.7 * (cx < 205)))  # From above and below they run together
            long = rng.uniform(7, 13) * (0.55 + 0.45 * min(r / 4.5, 1))
            bend = np.radians(rng.normal(-14, 8))
            q = [(x(cx + rng.uniform(-1, 1) + 5 * rng.random() ** 2 * (k < 9)), cy + up + at * r * 1.1)]
            for _ in range(5):
                q.append((q[-1][0] + s * np.cos(way) * long / 5, q[-1][1] - np.sin(way) * long / 5))
                way += bend / 5
            cv2.polylines(hairs, [np.round(np.array(q) * UNIT * fine * 8).astype(np.int32)], False, int(rng.uniform(150, 255) * ends * (1 - 0.35 * abs(at))), 2 if rng.random() < 0.25 else 1, cv2.LINE_AA, 3)
    # His stubble, a day or two old: densest on the upper lip and the chin, thinner up the cheeks without an edge
    short = np.zeros((SIDE * fine, SIDE * fine), np.uint8)
    x, y = rng.uniform(95, 385, 90000), rng.uniform(205, 348, 90000)
    aside = np.abs(x - 240)
    hump = lambda a, middle, wide: np.exp(-(((a - middle) / wide) ** 2))
    dense = 0.95 * hump(y, 236, 11) * step(-aside, -66, -46) + 0.9 * hump(aside, 62, 9) * hump(y, 262, 26) + 0.9 * hump(y, 309, 8) * step(-aside, -44, -20)
    dense = np.maximum(dense, (0.62 * step(y, 285, 325) + 0.50 * step(aside, 60, 110) * step(y, 225 + 0.1 * aside, 300)) * step(-aside, -142, -112)) * step(-y, -349, -322)
    take = (rng.random(len(x)) < dense) & (LIPS[(y * UNIT).astype(int), (x * UNIT).astype(int)] < 0.25)
    for cx, cy, a_ in zip(x[take], y[take], aside[take]):
        way, long = np.radians(rng.normal(0, 16)) + np.sign(cx - 240) * np.radians(8 + 0.18 * a_) * (cy < 290), rng.uniform(1.2, 3.4)
        q = np.array([(cx, cy), (cx + np.sin(way) * long, cy + np.cos(way) * long)])
        cv2.polylines(short, [np.round(q * UNIT * fine * 8).astype(np.int32)], False, int(rng.uniform(70, 190)), 1, cv2.LINE_AA, 3)
    short = cv2.resize(short, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    a = a * (1 - short) + short * np.array([0.060, 0.050, 0.046], np.float32)
    hairs = cv2.resize(hairs, (SIDE, SIDE // 3), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    cover = np.zeros((SIDE, SIDE), np.float32)
    cover[: len(hairs)] = np.clip(hairs * 1.25, 0, 1)
    shade = np.clip(0.20 * blurred(near, 1.8 * UNIT), 0, 1)[..., None]
    dark = np.array([0.014, 0.010, 0.008], np.float32)
    a = a * (1 - shade) + shade * np.array([0.055, 0.038, 0.030], np.float32)
    a = a * (1 - 0.8 * cover[..., None]) + 0.8 * cover[..., None] * dark
    edge = np.zeros((SIDE, SIDE), np.float32)
    for line in lids:
        cv2.polylines(edge, [np.round(line * 8).astype(np.int32)], False, 1, int(1.2 * UNIT), cv2.LINE_AA, 3)
    edge = np.clip(1.1 * blurred(edge, 0.5 * UNIT), 0, 1)[..., None] * 0.62
    return a * (1 - edge) + edge * np.array([0.055, 0.032, 0.026], np.float32)


def mended(a, cover, inside):
    """The picture as the calm face wants it, changed no more than it must be: each step was measured by how well a face recognizer still knows him."""
    rng = np.random.default_rng(5)
    grain = lambda x, y=0: (lambda g: g / g.std())(cv2.GaussianBlur(rng.normal(size=(SIDE, SIDE)).astype(np.float32), (0, 0), sigmaX=x, sigmaY=y or x))
    aside = np.abs(X - 240)
    red, l = a[..., 0] / np.maximum(a[..., 1], 1e-3), light(a)
    # Gaps: between the lips where teeth were, under the glasses' arms, and above, where hair is anyway
    lips = [(194, 266), (212, 254), (240, 250), (268, 254), (287, 266), (278, 286), (240, 293), (206, 286)]
    inner, mouth = area(lips, 0) > 0, area(MOUTH, 0) > 0
    teeth = cv2.dilate((inner & ((red < 1.55) | (l < 0.12) | (cover < 0.5))).astype(np.uint8), np.ones((13, 13))) > 0
    w = cover * inside * ~(teeth & inner)
    plain = cv2.erode(((cover > 0.5) & (l > 0.25) & (red < 2.2) & inside).astype(np.float32), np.ones((7, 7)))
    middle = np.clip((168 - aside) / 10, 0, 1)[..., None]
    fill = filled(a, w) * (1 - middle) + filled(a, plain) * middle
    hairy = np.maximum(np.clip((aside - 168 - np.clip((Y - 104) / 48, 0, 1) * 14) / 6, 0, 1) * (Y < 152), np.clip((9 - Y) / 4, 0, 1))[..., None]
    fill = fill * (1 - hairy) + np.array([0.035, 0.028, 0.022]) * hairy
    t = (blurred(cv2.erode(np.clip(w, 0, 1).astype(np.float32), np.ones((11, 11))), 4) * (w > 0))[..., None]
    a = (a * t + fill * (1 - t)).astype(np.float32)
    # No broad tone of a color that skin has not: what orange trees and a white sky have left
    low, near_mouth = blurred(a, 9), blurred(mouth, 12)[..., None]
    r, b = low[..., 0] / low[..., 1], low[..., 1] / low[..., 2]
    fix = np.stack([np.clip(r, 1.28, 1.72) / r, np.ones_like(r), b / np.clip(b, 1.12, 1.42)], 2)
    fix /= (light(low * fix) / light(low))[..., None]
    a = a * (fix * (1 - near_mouth) + near_mouth)
    skin = np.median(a[(aside < 100) & ((Y < 85) & (Y > 45) | (Y > 190) & (Y < 240) & (aside > 60))], 0)
    # The neck: one tone, into which the stubble's fades down; the ears: one tone, with half of their own shading
    neck, fading = step(Y, 322, 346)[..., None], step(-Y, -400, -345)[..., None]
    tone = skin * np.array([0.90, 0.87, 0.86], np.float32)
    under = (tone * (1 - fading) + blurred(a, 30)[int(318 * UNIT)][None] * fading) * (1 - 0.11 * np.clip(grain(1.0, 2.6) - 0.3, 0, 2.5) * fading[..., 0])[..., None]
    a = a * (1 - neck) + under * neck
    rim = blurred(np.clip((aside - 205) / 18, 0, 1) * (Y > 250), 12)[..., None]
    a = a * (1 - rim) + tone * rim
    ear = blurred((aside > 190) & (Y > 150) & (Y < 262), 10)[..., None]
    a = a * (1 - ear) + skin * np.array([1.0, 0.84, 0.80]) * (0.55 + 0.45 * np.clip(light(a) / light(skin), 0.3, 1.3))[..., None] * ear
    # The photos' gloss: no broad tone much brighter than the skin round it
    a = a / np.clip(light(blurred(a, 20)) / np.maximum(light(blurred(a, 110)) * 1.10, 1e-3), 1, 3)[..., None] ** 0.1
    a = a / np.maximum(light(blurred(a, 8)) / (light(skin) * 1.12), 1)[..., None] ** 0.1
    # What is left of the laugh's folds beside nose and mouth and under the eyes
    folds = 0.8 * both([(140, 215), (174, 180), (198, 196), (190, 236), (168, 262), (160, 305), (134, 300)], 9) + 0.6 * both([(118, 150), (205, 150), (190, 190), (130, 190)], 8)
    a = a * (1 + 0.4 * np.clip(folds, 0, 1)[..., None] * (np.clip(blurred(a, 50) / np.maximum(blurred(a, 6), 1e-3), 0.6, 1.8) - 1))
    # The creases about his nose are in its shape, not in its skin
    nose = both([(184, 202), (203, 174), (240, 192), (240, 238), (210, 244), (184, 238)], 7)
    even = filled(a, (1 - np.clip(nose * 1.2, 0, 1)) * (light(a) > 0.2))
    a = a * (1 + 0.35 * nose[..., None] * (np.clip((0.6 * blurred(even, 25) + 0.4 * blurred(a, 40)) / np.maximum(blurred(a, 4), 1e-3), 0.5, 2.5) - 1))
    # The same broad tones left and right: what differs is the photos' light
    hair = blurred(light(blurred(a, 12)) < 0.45 * light(skin), 10)[..., None]
    hair, low = np.maximum(hair, hair[:, ::-1]), blurred(a, 22)
    a = a * (1 + (np.clip(0.5 * (low + low[:, ::-1]) / np.maximum(low, 1e-3), 0.6, 1.6) - 1) * (1 - np.clip(1.5 * hair, 0, 1)))
    a = a * (1 + (0.025 * grain(1.6) + 0.02 * grain(9)) * (1 - t[..., 0] * (1 - neck[..., 0])))[..., None]  # Gaps have grain too
    a = (a * (SKIN / skin)).astype(np.float32)
    # His glasses throw the same thin shadows in all photos: where they lie, the skin beside them
    line = np.zeros((SIDE, SIDE), np.uint8)
    for q, wide in (([(119, 114), (120, 133), (125, 152), (133, 171), (148, 189), (172, 198), (192, 194), (207, 178), (219, 156), (227, 134), (226, 124)], 7), ([(213, 139), (214, 147)], 9), ([(60, 139), (121, 137)], 6)):
        for s in (-1, 1):
            cv2.polylines(line, [np.round(np.array([(240 + s * (240 - x), y) for x, y in q]) * UNIT).astype(np.int32)], False, 255, int(wide * UNIT), cv2.LINE_AA)
    brow = about_his_brows(4)
    own = about_his_brows(0)[..., None] * 0.35  # A little lighter between the hairs that are drawn over it
    a = a * (1 - own) + own * np.maximum(a, 0.16 * SKIN)
    line = blurred(line / 255, 0.8 * UNIT) * (1 - about_his_brows(0))
    a = a * (1 - line[..., None]) + blurred(filled(a, line < 0.02), 1.5 * UNIT) * (1 + 0.02 * grain(1.6) + 0.015 * grain(5))[..., None] * line[..., None]
    # The stubble's hairs are gray brown in any light, not golden
    low = blurred(a, 2.2 * UNIT)
    clear = (light(a) / np.maximum(light(low), 1e-3))[..., None]
    beard = (np.clip(BEARD * 1.4 + np.clip((aside - 120) / 20, 0, 1) * (Y > 200) * step(-Y, -350, -325), 0, 1) * (1 - np.clip(1.4 * LIPS, 0, 1)) * np.clip((Y - 195) / 20, 0, 1))[..., None]
    a = a * (1 - beard) + beard * low * np.clip(clear, 0.25, 1.5) ** np.array([1.10, 1.0, 0.88], np.float32) * np.array([0.76, 0.84, 0.92], np.float32)
    # No trace of the lenses' edges
    edge = np.clip(6 * blurred(np.abs(blurred(LENSES, 1.5 * UNIT) - 0.5) < 0.47, 1.5 * UNIT), 0, 1)[..., None] * (1 - beard) * (1 - np.clip(8 * blurred(brow, 4), 0, 1))[..., None] * (Y > 60)[..., None] * (1 - np.clip(1.5 * hair, 0, 1))
    a = a * (1 - edge) + edge * blurred(a, 5 * UNIT) * (1 + 0.02 * grain(1.6) + 0.015 * grain(5))[..., None]
    # Nor is skin red where his hair begins over it
    l = light(a)[..., None]
    dark = np.clip(1 - l / (0.8 * light(SKIN)), 0, 1)
    edge = (np.clip(np.maximum((104 - Y) / 20, (aside - 125) / 15), 0, 1) * (Y < 215) * (1 - np.clip(8 * blurred(brow, 4), 0, 1)))[..., None] * 0.9
    edge = np.maximum(edge, 0.5 * blurred(LENSES, 4 * UNIT)[..., None])  # And none about his eyes
    tone = SKIN / light(SKIN) * (1 - dark) + np.array([1.10, 0.99, 0.90], np.float32) * dark
    a = a * (1 - edge) + edge * l * tone
    # His lips are rose, not orange
    rose = np.clip(1.3 * blurred(LIPS, 3 * UNIT), 0, 1)[..., None]
    l = light(a)[..., None]
    a = a * (1 - 0.75 * rose) + 0.75 * rose * l * np.clip(a / l, (1.28, 0.70, 0.50), (1.62, 0.88, 0.95)) * np.array([1.0, 0.98, 1.12], np.float32)
    # Within the lips, where teeth were, their own red goes on, with its fine furrows
    ring = (cv2.dilate(inner.astype(np.uint8), np.ones((29, 29))) > 0) & ~inner & (np.abs(X - 240) < 30)
    whole = blurred(cv2.dilate(inner.astype(np.uint8), np.ones((9, 9))), 1.3 * UNIT)[..., None]
    a = a * (1 - whole) + whole * np.median(a[ring], 0) * 0.55 * (1 + 0.04 * grain(2.0, 14))[..., None]
    return np.clip(a, 0.003, 1).astype(np.float32)


def grown(h, a):
    """How far each place of the head is grown with hair: by the picture on the face, behind by a line from the ears to the nape; and a sideburn before each ear. And which are the ears."""
    v, rest = h["v"][:HEAD], h["rest"][:HEAD]
    face = (h["M"] == 0) & (h["F"].max(1) < HEAD)
    flat = np.zeros((HEAD, 2))
    flat[h["F"][face].ravel()] = h["vt"][h["T"][face].ravel()]
    x, y = flat[:, 0] * 480, (1 - flat[:, 1]) * 480
    i = (np.clip((y * UNIT).astype(int), 8, SIDE - 9), np.clip((x * UNIT).astype(int), 8, SIDE - 9))
    on_face = np.isin(np.arange(HEAD), h["F"][face])
    aside = np.abs(x - 240)
    out = step(-light(blurred(a, 6))[i], -0.24, -0.12) * ((y < 78) | (aside > 128)) * (y < 190) * ~((aside > 186) & (y > 150)) * on_face
    line = -0.066 + 0.050 * step(np.arctan2(np.abs(v[:, 0]), -(v[:, 1] + 0.085)), 0.35, 1.25)
    out = np.where(on_face, out, step(v[:, 2] - line, -0.012, 0.016))
    ears = (np.abs(rest[:, 0]) > 6.9) & (rest[:, 1] > -2.3) & (rest[:, 1] < 3.9) & (rest[:, 2] < 2.3) & (rest[:, 2] > -2.2)
    out[ears] = 0
    for s in (-1, 1):
        ear = v[ears & (v[:, 0] * s > 0)]
        top = ear[:, 2].max()
        ahead = ear[ear[:, 2] > top - 0.03][:, 1].max()
        down = (top + 0.004 - v[:, 2]) / 0.036
        wide = 0.026 * (1 - 0.62 * np.clip(down, 0, 1))
        burn = step(v[:, 1] - ahead + 0.004, 0, 0.004) * step(ahead + 0.001 + wide - v[:, 1], -0.002, 0.002) * (down > -0.6) * step(-down, -1.10, -0.85) * (v[:, 0] * s > 0.05) * ~ears
        out = np.maximum(out, burn)
    return out, ears, blurred(a, 5)[i], face


def shape(a):
    """Slopes of what stands out of the skin and what lies in it, by the picture's fine tones, and how rough it is: oily on brow and nose, dull where stubble is."""
    l = np.log(np.maximum(light(a), 0.02))
    smooth = 1 - 0.9 * np.clip(BEARD * 1.5, 0, 1) * (1 - LIPS)  # Stubble is color, not relief
    high = np.clip(blurred(l, 1.0) - blurred(l, 7), -0.35, 0.35) * smooth * (1 - 0.6 * blurred(blurred(l, 9) < np.log(0.16), 6))
    slopes = [0.5 - 0.5 * 7.0 * cv2.Sobel(high, cv2.CV_32F, *d, ksize=3) / 8 for d in ((1, 0), (0, 1))]
    spot = lambda x, y, rx, ry: np.exp(-(((X - x) / rx) ** 2) - ((Y - y) / ry) ** 2)
    oily = np.clip(spot(240, 110, 70, 45) + spot(240, 190, 28, 45) + 0.5 * spot(140, 190, 40, 30) + 0.5 * spot(340, 190, 40, 30) + 0.4 * spot(240, 330, 40, 20), 0, 1)
    beard = np.clip(spot(240, 300, 110, 80) * 1.1, 0, 1) * (1 - spot(240, 275, 55, 30))
    rough = 0.56 - 0.14 * oily + 0.06 * beard - 0.14 * np.clip(spot(240, 272, 52, 26) * 1.3, 0, 1)
    uneven = blurred(np.random.default_rng(1).normal(size=l.shape), 14)
    return cv2.resize(np.clip(np.stack([*slopes, rough + 0.025 * uneven / uneven.std()], -1), 0, 1).astype(np.float32), (1024, 1024), interpolation=cv2.INTER_AREA)


def cloth():
    """The folds of the shirt that the hoodie is made from, and of the trousers."""
    from pilot import more

    n = Image.open(io.BytesIO(more("clothes/male_casualsuit03/male_casualsuit03_normal.png"))).convert("RGBA").resize((1024, 1024), Image.LANCZOS)
    n = np.asarray(n).astype(np.float32) / 255
    a = np.where((n[..., 3:] < 0.5) | (n[..., :3].sum(-1, keepdims=True) < 0.3), np.array([0.5, 0.5, 1], np.float32), n[..., :3])
    y, x = np.mgrid[:1024, :1024] / 1024
    shirt = ((y > 0.60) | (x < 0.055) | (x > 0.83))[..., None]
    a = np.where(shirt, 0.5 + (blurred(a, 3.5) - 0.5) * 1.25, a)  # Without its stitches and stripes
    return np.dstack([a[..., :2], np.full(y.shape, 0.5)])


def save(name, a, quality):
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(OUT / name, quality=quality, speed=4)
    print(name, f"{(OUT / name).stat().st_size / 1e6:.2f} MB")


def main(folder: Path):
    model, pictures, cameras, person, stands = fitted(folder)
    sheet = Sheet(model)
    photos = {n: dict(zip(("color", "seen", "n"), laid(model, sheet, pictures[n], cameras[n], person, stands[n]))) for n in WORTH}
    head = np.load(OUT / "pilot-head.npz")["v"][:HEAD]
    for n in THROUGH:
        photos[n]["rims"] = framed(model, sheet, pictures[n], cameras[n], person, stands[n], head)
    unlit(sheet, photos)
    a = mended(*together(sheet, photos), sheet.on)
    from scipy.spatial import cKDTree

    on_face, spots = cKDTree(sheet.at(model.mean)), np.argwhere(sheet.on)[:, ::-1]
    corners, shares = (np.load(RAW / "pilot-marks.npz")[k] for k in ("arr_0", "arr_1"))
    lid = lambda marks: spots[on_face.query((model.mean[corners[marks]] * shares[marks][..., None]).sum(1))[1]].astype(float)
    a = brows_and_lids(a, [lid([33, 246, 161, 160, 159, 158, 157, 173, 133]), lid([263, 466, 388, 387, 386, 385, 384, 398, 362])])
    h = dict(np.load(OUT / "pilot-head.npz"))
    hair, ears, rim, face = grown(h, a)
    np.savez(OUT / "pilot-head.npz", **h | dict(grown=hair, ears=ears, rim=rim, skin=SKIN))
    np.save(OUT / "pilot-albedo.npy", cv2.resize(a, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float16))  # For the figure from afar
    # Under the hair's edge and the sideburns the skin is dark with its roots
    flat = np.c_[h["vt"][:, 0] * 1024, (1 - h["vt"][:, 1]) * 1024, np.ones(len(h["vt"]))]
    which, where, _ = raster(flat, h["T"][face], 1024, 1024)
    roots = cv2.resize(blurred(np.where(which >= 0, (hair[h["F"][face][which]] * where).sum(-1), 0), 2.5), (SIDE, SIDE))
    strands = cv2.GaussianBlur(np.random.default_rng(4).normal(size=(SIDE, SIDE)).astype(np.float32), (0, 0), sigmaX=1.0, sigmaY=8)
    strands /= strands.std()
    k = step(roots + 0.10 * strands * np.clip(roots * 5, 0, 1), 0.35, 1.0)[..., None] * 0.85
    dark = np.array([0.030, 0.025, 0.022]) * (1 + 0.5 * np.clip(strands, -1, 2))[..., None]
    a = a * (1 - k) + k * np.minimum(a, dark)
    np.save(OUT / "pilot-skin.npy", a.astype(np.float16)) if "--keep" in sys.argv else None
    save("pilot-skin.avif", np.where(a < 0.0031, a * 12.92, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - 0.055), 78)
    save("pilot-skin-shape.avif", shape(a), 70)
    save("pilot-cloth.avif", cloth(), 66)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
