"""The pilot's skin from the photos that pilot_face.py has fitted his head to:

    python pilot_skin.py <folder with his photos>

Each photo is laid on the model's picture of a face (UV), its light taken out by what an even sky and sun would make of the head's shape, and all are put
together: the broad tones of all, the fine ones of whichever shows a place best. Photo 77, close by and without his glasses, gives the brows and the eyes'
surroundings, mirrored for his left half. What the laugh, the glasses, the hair and the clothes have left there is taken out again.

Writes out/pilot-skin.avif (color), pilot-skin-shape.avif (slopes of pores and stubble, and roughness), pilot-cloth.avif (the clothes' folds, from MakeHuman's),
and adds to out/pilot-head.npz where his hair grows."""
import io, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from layers import OUT
from pilot_face import FACE, HEAD, fitted, normals, on_picture, raster
from pilot_hair import step

SIDE = 2048
UNIT = SIDE / 480  # Places on the picture are given below as if it were 480 wide, from its upper left
SKIN = np.array([0.59, 0.385, 0.285], np.float32)  # Its mean albedo, linear (judged beside the photos): these do not say how much light fell on him
SPREAD = ("77", "92", "109", "112", "115", "28", "29", "91", "121", "16", "86")
WORTH = {"77": 3, "92": 1.3, "109": 1.2, "112": 1.6, "115": 1.2, "28": 1.1, "29": 1.1, "91": 0.5, "121": 0.5, "16": 1.2, "86": 0.9}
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


def melted(pictures, levels=6):
    """Pictures and their weights, blended band by band (Burt and Adelson): broad tones over a wide seam, fine ones over a narrow one."""
    sums, weights = [0] * (levels + 1), [0] * (levels + 1)
    for a, w in pictures:
        for k in range(levels + 1):
            smaller = cv2.pyrDown(a) if k < levels else None
            sums[k] = sums[k] + (a if smaller is None else a - cv2.pyrUp(smaller, dstsize=a.shape[1::-1])) * w[..., None]
            weights[k] = weights[k] + w[..., None]
            if k < levels:
                a, w = smaller, cv2.pyrDown(w)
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


def harmonics(n):
    x, y, z = n.T
    return np.c_[np.ones_like(x), x, y, z, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y]


def unlit(sheet, photos):
    """Divides the light out of each photo: skin of one tone under light from all around, of nine numbers a color, fitted where there is nothing but skin."""
    beard, lips = BEARD[sheet.on], LIPS[sheet.on]
    guess = np.array([0.60, 0.38, 0.285]) * (1 - 0.35 * beard[:, None] * np.array([1.1, 0.95, 0.85]))
    for name, q in photos.items():
        q["w"] = np.clip((q["seen"] - 0.2) / 0.5, 0, 1) ** 1.5 * (1 if name == "77" else 1 - LENSES[sheet.on])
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
        if name not in ("28", "29", "16", "86", "115", "121"):
            w = w * np.clip((358 - y) / 10, 0, 1)
        if name in ("112", "115", "121"):
            w = w * ~((y > 322) & (x < (250 if name == "115" else 230)))
        if name in ("16", "86", "28", "29"):
            w = w * np.clip(((385 if name == "86" else 372) - y) / 12, 0, 1)
        if name in ("16", "29", "28"):
            w = w * (1 - np.clip((y - 325) / 12, 0, 1) * np.clip((x - 150) / 25, 0, 1))
        q["w"] = w
    sheets = [(sheet.picture(q["skin"]), sheet.picture(q["w"]) * WORTH[n]) for n, q in photos.items()]
    a, w = sheets[0]
    sheets.append((a[:, ::-1].copy(), w[:, ::-1] * LENSES * 0.9 * np.clip((np.arange(SIDE) / SIDE - 0.535) / 0.03, 0, 1)))
    for i, (a, w) in enumerate(sheets):
        shown = cv2.erode((w > 0.02).astype(np.uint8), np.ones((15, 15)))
        sheets[i] = a, w * blurred(shown, 6) * shown
    weight = sum(np.minimum(w, 2) ** 1.5 for _, w in sheets)
    mean = filled(sum(a * (np.minimum(w, 2) ** 1.5)[..., None] for a, w in sheets) / np.maximum(weight, 1e-5)[..., None], np.clip(weight * 8, 0, 1))
    broad, best = blurred(mean, 60), sum(np.clip(w, 0, 9) ** 5 for _, w in sheets)
    bands = []
    for a, w in sheets:
        t = np.clip(w * 10, 0, 1)[..., None]
        f = a * t + mean * (1 - t)
        f = f * (1 + (np.clip(broad / np.maximum(blurred(f, 60), 1e-3), 0.6, 1.6) - 1) * 0.8)
        bands.append((f.astype(np.float32), (np.clip(w, 0, 9) ** 5 / np.maximum(best, 1e-12)).astype(np.float32)))
    return melted(bands), np.clip(weight * 4, 0, 1)


def mended(a, cover, inside):
    """The picture as the calm face wants it."""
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
    neck, fading = np.clip((Y - 340) / 16, 0, 1)[..., None], step(-Y, -411, -336)[..., None]
    tone = skin * np.array([0.90, 0.87, 0.86], np.float32)
    under = (tone * (1 - fading) + blurred(a, 30)[int(334 * UNIT)][None] * fading) * (1 - 0.10 * np.clip(grain(1.1, 3.2) - 0.3, 0, 3) * fading[..., 0])[..., None]
    a = a * (1 - neck) + under * neck
    rim = blurred(np.clip((aside - 205) / 18, 0, 1) * (Y > 250), 12)[..., None]
    a = a * (1 - rim) + tone * rim
    ear = blurred((aside > 190) & (Y > 150) & (Y < 262), 10)[..., None]
    a = a * (1 - ear) + skin * np.array([1.0, 0.84, 0.80]) * (0.55 + 0.45 * np.clip(light(a) / light(skin), 0.3, 1.3))[..., None] * ear
    # The photos' gloss: no broad tone much brighter than the skin round it
    a = a / np.clip(light(blurred(a, 20)) / np.maximum(light(blurred(a, 110)) * 1.10, 1e-3), 1, 3)[..., None]
    a = a / np.maximum(light(blurred(a, 8)) / (light(skin) * 1.12), 1)[..., None]
    # The laugh's folds beside nose and mouth and under the eyes; and what is left of teeth in the lips' corners
    corner = both([(174, 256), (206, 250), (212, 278), (186, 288)], 4)
    dull = (a[..., 0] / np.maximum(a[..., 2], 1e-3) < 2.0) | (light(a) > 0.76 * light(skin))
    k = np.clip(corner * blurred(cv2.dilate(dull.astype(np.uint8), np.ones((9, 9))), 3), 0, 1)[..., None]
    a = a * (1 - k) + blurred(a, 22) * np.array([0.86, 0.72, 0.72]) * k
    folds = 0.95 * both([(140, 215), (174, 180), (198, 196), (190, 236), (168, 262), (160, 305), (134, 300)], 9) + 0.55 * both([(118, 150), (205, 150), (190, 190), (130, 190)], 8)
    a = a * (1 + np.clip(folds, 0, 1)[..., None] * (np.clip(blurred(a, 60) / np.maximum(blurred(a, 5), 1e-3), 0.6, 1.8) - 1))
    # The same broad tones left and right: what differs is the photos' light
    hair = blurred(light(blurred(a, 12)) < 0.45 * light(skin), 10)[..., None]
    hair, low = np.maximum(hair, hair[:, ::-1]), blurred(a, 22)
    a = a * (1 + (np.clip(0.5 * (low + low[:, ::-1]) / np.maximum(low, 1e-3), 0.6, 1.6) - 1) * (1 - np.clip(1.5 * hair, 0, 1)))
    a = a * (1 + (0.025 * grain(1.6) + 0.02 * grain(9)) * (1 - t[..., 0] * (1 - neck[..., 0])))[..., None]  # Gaps have grain too
    a = (a * (SKIN / skin)).astype(np.float32)
    # The stubble as dark and as clear as it is
    beard = np.clip(area([(108, 262), (160, 226), (182, 214), (298, 214), (320, 226), (372, 262), (384, 330), (345, 372), (135, 372), (96, 330)], 26) - LIPS, 0, 1)[..., None]
    low, lower = blurred(a, 9), blurred(a, 16)
    gray = low * (0.25 + 0.75 * (light(lower) / light(SKIN))[..., None] * SKIN / np.maximum(lower, 1e-3))
    clear = np.clip(light(a) / np.maximum(light(low), 1e-3), 0.2, 3)[..., None] ** 1.85
    mole = np.clip((light(low) / np.maximum(light(lower), 1e-3) - 0.80) / 0.1, 0, 1)[..., None]
    a = (a * (1 - beard) + beard * (mole * gray * 0.84 * clear + (1 - mole) * a)).astype(np.float32)
    # Hairs are gray brown in every light, not golden; only what is broader, as moles are, keeps its color
    low, lower = blurred(a, 4.5), blurred(a, 16)
    warm = SKIN * (np.array([1.05, 1.0, 0.93], np.float32) + beard * np.array([-0.13, 0.0, 0.10], np.float32))
    tone = 0.35 * lower / light(lower)[..., None] + 0.65 * warm / light(warm)[..., None]
    mole = (np.clip((0.72 - light(blurred(a, 7)) / light(lower)) / 0.06, 0, 1) * np.clip((270 - Y) / 20, 0, 1))[..., None]
    k = ((0.55 + 0.45 * np.clip((Y - 195) / 20, 0, 1)) * (1 - LIPS) * (1 - np.clip(1.5 * hair[..., 0], 0, 1)))[..., None]
    a = a * (1 - k) + k * (light(low)[..., None] * (low / light(low)[..., None] * mole + tone * (1 - mole))) * (light(a) / np.maximum(light(low), 1e-3))[..., None]
    # The lips whole: of one red, with their fine furrows
    whole = cv2.dilate(inner.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(11 * UNIT),) * 2))
    whole = blurred(np.maximum(whole, np.roll(whole, -int(3 * UNIT), 0) * (Y < 268)), 1.6 * UNIT)[..., None]
    rose = np.array([0.390, 0.178, 0.150], np.float32) * light(SKIN) / 0.385 * 0.95
    a = a * (1 - whole) + whole * rose * (1 + 0.05 * grain(2.0, 14) - 0.16 * np.exp(-(((Y - 262) / 7) ** 2)))[..., None]
    rim = np.clip(LIPS[..., None] - whole, 0, 1)
    a = (a * (1 - rim) + rim * 0.5 * (a + rose * np.clip(light(a) / light(rose), 0.7, 1.3)[..., None])).astype(np.float32)
    # About the mouth the laugh has drawn the beard together in some places and apart in others
    k = np.clip(area([(176, 216), (304, 216), (312, 262), (290, 250), (240, 244), (190, 250), (168, 262)], 6) + area([(200, 294), (280, 294), (276, 322), (204, 322)], 6), 0, 1)[..., None] * (1 - whole)
    free = 1 - np.clip(whole * 1.3, 0, 1)
    wide, near = (blurred(a * free, s) / np.maximum(blurred(free, s), 0.02)[..., None] for s in (26, 7))
    a = a * (1 + 0.62 * k * (np.clip(wide / np.maximum(near, 1e-3), 0.5, 2) - 1))
    # The brows as black as they are
    l, above = light(a), np.clip((165 - Y) / 15, 0, 1)
    a = a * (1 - above + above * np.where(l < 0.2, np.maximum(l / 0.2, 0.05) ** 0.6, 1))[..., None]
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
    out = np.where(on_face, out, step(v[:, 2] - line, -0.006, 0.010))
    ears = (np.abs(rest[:, 0]) > 6.9) & (rest[:, 1] > -2.3) & (rest[:, 1] < 3.9) & (rest[:, 2] < 2.3) & (rest[:, 2] > -2.2)
    out[ears] = 0
    for s in (-1, 1):
        ear = v[ears & (v[:, 0] * s > 0)]
        top = ear[:, 2].max()
        ahead = ear[ear[:, 2] > top - 0.03][:, 1].max()
        down = (top + 0.004 - v[:, 2]) / 0.042
        wide = 0.021 * (1 - 0.72 * np.clip(down, 0, 1))
        burn = step(v[:, 1] - ahead + 0.004, 0, 0.004) * step(ahead + 0.001 + wide - v[:, 1], -0.002, 0.002) * (down > -0.6) * step(-down, -1.05, -0.9) * (v[:, 0] * s > 0.05) * ~ears
        out = np.maximum(out, burn)
    return out, ears, blurred(a, 5)[i], face


def shape(a):
    """Slopes of what stands out of the skin and what lies in it, by the picture's fine tones, and how rough it is: oily on brow and nose, dull where stubble is."""
    l = np.log(np.maximum(light(a), 0.02))
    high = np.clip(blurred(l, 1.0) - blurred(l, 7), -0.35, 0.35) * (1 - 0.6 * blurred(blurred(l, 9) < np.log(0.16), 6))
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
    photos = {n: dict(zip(("color", "seen", "n"), laid(model, sheet, pictures[n], cameras[n], person, stands[n]))) for n in SPREAD}
    unlit(sheet, photos)
    a = mended(*together(sheet, photos), sheet.on)
    h = dict(np.load(OUT / "pilot-head.npz"))
    hair, ears, rim, face = grown(h, a)
    np.savez(OUT / "pilot-head.npz", **h | dict(grown=hair, ears=ears, rim=rim, skin=SKIN))
    np.save(OUT / "pilot-albedo.npy", cv2.resize(a, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float16))  # For the figure from afar
    # Under the hair's edge and the sideburns the skin is dark with its roots
    flat = np.c_[h["vt"][:, 0] * 1024, (1 - h["vt"][:, 1]) * 1024, np.ones(len(h["vt"]))]
    which, where, _ = raster(flat, h["T"][face], 1024, 1024)
    roots = cv2.resize(blurred(np.where(which >= 0, (hair[h["F"][face][which]] * where).sum(-1), 0), 2.5), (SIDE, SIDE))
    strands = cv2.GaussianBlur(np.random.default_rng(4).normal(size=(SIDE, SIDE)).astype(np.float32), (0, 0), sigmaX=1.4, sigmaY=9)
    strands /= strands.std()
    k = step(roots + 0.16 * strands, 0.42, 0.80)[..., None]
    dark = np.array([0.030, 0.025, 0.022]) * (1 + 0.5 * np.clip(strands, -1, 2))[..., None]
    a = a * (1 - k) + k * np.minimum(a, dark)
    save("pilot-skin.avif", np.where(a < 0.0031, a * 12.92, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - 0.055), 78)
    save("pilot-skin-shape.avif", shape(a), 70)
    save("pilot-cloth.avif", cloth(), 66)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
