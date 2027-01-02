"""The pilot's head from photos of him: one shape, and for each photo a camera and an expression, fitted to all of them together.

    python pilot_face.py <folder with his photos>     then pilot_skin.py (the same), and pilot.py

The face is ICT-FaceKit's (USC Institute for Creative Technologies, MIT license): 100 identity shapes and 53 expressions of a whole head. What holds it to the
photos are MediaPipe's 478 landmarks (Apache 2.0), marks set by hand on his ears and on two profiles, and the contours of his jaw, traced by hand. Beyond the
model's own shapes it may bend by some millimetres where the photos ask for it. In the photos he laughs; the head that comes out has a calm expression.

Writes raw/pilot-fit.npy, and out/pilot-head.npz: places [m] from between his eyes' centers, x to his right, y ahead, z up. The photos stay where they are."""
import functools, json, sys
from pathlib import Path

import cv2
import numba
import numpy as np
from PIL import Image

from fetch import get
from layers import OUT, RAW

MODEL = "https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/"
LANDMARKER = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
APART = 0.0596  # Between his eyeballs' middles [m], which gives the head its size (a photo does not): 23.8 cm from chin to crown, and lenses 47 mm wide
FACE, HEAD = 9409, 11248  # Of the model's vertices: the face's, and with the back of the head and the neck

# Where his head is on each photo of the session, by its number: the middle over the picture's width and height, half a side over the width; the focal length [mm] on 35.9 mm
CROPS = {"92": (0.51, 0.32, 0.19, 70), "90": (0.52, 0.31, 0.14, 70), "91": (0.495, 0.27, 0.15, 70), "109": (0.585, 0.44, 0.14, 70), "112": (0.44, 0.255, 0.20, 135), "115": (0.46, 0.32, 0.17, 135),
         "16": (0.42, 0.235, 0.2, 65), "28": (0.32, 0.27, 0.18, 135), "29": (0.34, 0.27, 0.18, 135), "47": (0.34, 0.235, 0.16, 51), "82": (0.63, 0.34, 0.06, 70), "86": (0.6, 0.275, 0.12, 47),
         "102": (0.53, 0.29, 0.14, 70), "121": (0.605, 0.25, 0.16, 51), "113": (0.495, 0.333, 0.122, 135), "7": (0.336, 0.313, 0.195, 51), "76": (0.615, 0.328, 0.199, 70), "63": (0.57, 0.244, 0.172, 135), "62": (0.543, 0.241, 0.153, 135)}
# And the boxes [px] on the pictures of his website, whose cameras are not known
OTHERS = {"headshot": (100, 0, 580, 480), "portrait": (90, 0, 460, 470), "github": (0, 0, 460, 460)}
MARKED = ("16", "86")  # Profiles, in which MediaPipe finds no face
# Marks by hand on the crops [px]. On an ear: its top, its rearmost place, its lobe's lower end, the tragus, and halfway down its rear edge; a brow's outer end and its top, a corner of the mouth; else a landmark's number
MARKS = {
    "16": {"right top": (365, 470), "right rear": (299, 560), "right lobe": (395, 752), "right tragus": (428, 645), "right edge": (338, 685), "tip": (1020, 880), "chin": (812, 1130), "menton": (715, 1212),
           "mouthR": (738, 963), "brow endR": (832, 658), "browR": (955, 622), 33: (908, 722), 129: (864, 868), 0: (893, 970), 17: (845, 1085)},
    "86": {"left top": (608, 460), "left rear": (661, 523), "left lobe": (590, 623), "left tragus": (563, 560), "left edge": (637, 585), "chin": (278, 815), "menton": (320, 850),
           "mouthL": (347, 707), "brow endL": (328, 516), 263: (300, 536), 358: (279, 632), 0: (258, 685), 17: (268, 770)},
    "28": {"right top": (52, 460), "right rear": (17, 530), "right lobe": (178, 785), "right tragus": (190, 640), "right edge": (75, 690)},
    "92": {"right rear": (202, 590), "right lobe": (275, 872), "left rear": (1177, 640), "left lobe": (1087, 912)},
    "91": {"left rear": (919, 480), "left lobe": (858, 692), "left edge": (900, 585), "right rear": (172, 490), "right lobe": (232, 705), "right edge": (197, 600)},
    "113": {"left top": (731, 343), "left rear": (748, 407), "left lobe": (718, 531)},
    "112": {"left top": (1205, 403), "left rear": (1232, 500), "left lobe": (1190, 742)},
}
EAR = {"top": (-0.2, 3.6), "rear": (-1.65, 1.8), "lobe": (1.2, -1.98), "tragus": (1.25, 0.3), "edge": (-1.05, -0.35)}  # On the model: z and y
# The jaw's contour, traced on the crops [px]
CONTOURS = {
    "113": (261, 636, 278, 674, 299, 715, 323, 749, 353, 779, 389, 802, 426, 816, 470, 823, 515, 821, 559, 812, 601, 795, 639, 766, 668, 734, 690, 699, 706, 661, 718, 623),
    "92": (283, 871, 289, 918, 298, 976, 324, 1047, 365, 1129, 406, 1188, 465, 1253, 536, 1306, 606, 1339, 677, 1353, 748, 1343, 818, 1320, 889, 1271, 953, 1188, 1006, 1106, 1048, 1035, 1069, 953, 1075, 908),
    "91": (237, 734, 249, 795, 268, 847, 298, 903, 333, 951, 398, 999, 459, 1034, 520, 1049, 581, 1047, 650, 1025, 711, 995, 772, 934, 807, 882, 837, 821, 849, 769),
    "112": (336, 888, 368, 1000, 418, 1100, 493, 1194, 593, 1275, 680, 1313, 768, 1323, 855, 1313, 955, 1288, 1043, 1231, 1105, 1163, 1149, 1075, 1180, 975, 1190, 875),
    "109": (240, 800, 249, 900, 268, 1013, 311, 1125, 386, 1225, 474, 1313, 561, 1365, 661, 1381, 774, 1356, 874, 1306, 974, 1238, 1061, 1150, 1124, 1063, 1155, 963, 1174, 875),
    "28": (1125, 700, 1110, 767, 1098, 825, 1079, 892, 1054, 967, 1021, 1033, 992, 1100, 962, 1167, 942, 1217, 908, 1254, 858, 1279, 792, 1296, 733, 1304),
    "29": (1209, 708, 1212, 783, 1207, 858, 1197, 933, 1180, 1000, 1159, 1067, 1126, 1142, 1097, 1200, 1059, 1258, 1022, 1300),
}
# What he looks like while he watches his glider: as in photo 113, the one in which he smiles with his mouth closed, a little less so, as much on either side, with open eyes, and his lips as thin as they are there
CALM, LESS = "113", 0.80
OPEN = dict(eyeBlink_L=0.20, eyeBlink_R=0.22, eyeSquint_L=0.40, eyeSquint_R=0.42, eyeWide_L=0.0, eyeWide_R=0.0, browDown_L=0.36, browDown_R=0.30, browOuterUp_L=0.0, browOuterUp_R=0.0,
            mouthRollLower=0.50, mouthRollUpper=0.45)

# How his nose differs from what the landmarks say: where (on either side), how wide round that, and how far it goes [cm, the model's axes]
NOSE = (((1.0, 0.12, 11.65), (0.70, 0.42, 0.60), (0.0, -0.40, 0.0)), ((1.85, -0.45, 10.7), (0.65, 0.85, 1.0), (-0.17, 0.0, 0.0)))

# MediaPipe's numbers: the face's outline, which slides over the skin as the head turns, and the lips
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191, 76, 77, 90, 180, 85, 16, 315, 404, 320,
        307, 306, 408, 304, 303, 302, 11, 72, 73, 74, 184, 62, 96, 89, 179, 86, 15, 316, 403, 319, 325, 292, 407, 272, 271, 268, 12, 38, 41, 42, 183]
# The model's own 68 landmarks (Multi-PIE), from its README: the brows, and the lips' outer line
BROWS, MOUTH = ((268, 493, 1914, 2044, 1401), (3615, 4240, 4114, 2734, 2509)), (5708, 5695, 2081, 0, 4275, 6200, 6213, 6346, 6461, 5518, 5957, 5841)
MENTON, LIPS_MEET = 966, (5533, 5517)  # Its chin from below; the upper lip's and the lower one's middle where they touch


##### Drawing

@numba.njit(cache=True, fastmath=True)
def raster(p, tri, h, w):
    """Which triangle is seen at each pixel, where on it, and how far off; `p`: x and y on the picture, and the distance."""
    far, which, where = np.full((h, w), 1e30), np.full((h, w), -1, np.int32), np.zeros((h, w, 3), np.float32)
    for f in range(len(tri)):
        a, b, c = p[tri[f, 0]], p[tri[f, 1]], p[tri[f, 2]]
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(d) < 1e-12 or a[2] <= 0 or b[2] <= 0 or c[2] <= 0:
            continue
        for y in range(max(int(np.ceil(min(a[1], b[1], c[1]) - 0.5)), 0), min(int(np.floor(max(a[1], b[1], c[1]) - 0.5)), h - 1) + 1):
            for x in range(max(int(np.ceil(min(a[0], b[0], c[0]) - 0.5)), 0), min(int(np.floor(max(a[0], b[0], c[0]) - 0.5)), w - 1) + 1):
                px, py = x + 0.5, y + 0.5
                u = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) / d
                v = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) / d
                t = 1 - u - v
                if u < -1e-9 or v < -1e-9 or t < -1e-9:
                    continue
                z = 1 / (u / a[2] + v / b[2] + t / c[2])
                if z < far[y, x]:
                    far[y, x], which[y, x] = z, f
                    where[y, x, 0], where[y, x, 1], where[y, x, 2] = u / a[2] * z, v / b[2] * z, t / c[2] * z
    return which, where, far


def normals(v, tri):
    n, k = np.zeros_like(v), np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    for i in range(3):
        np.add.at(n, tri[:, i], k)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def turned(r):
    """From the model's axes (x to its left, y up, z ahead) to the camera's (x right, y down, z ahead), after the turn `r` [rad, axis times angle]."""
    return cv2.Rodrigues(np.asarray(r, float))[0] @ np.diag([1.0, -1, -1])


def on_picture(v, stand, camera, size=1.0):
    """Places on the picture and distances, and the places in the camera's axes."""
    x = v @ turned(stand["r"]).T + stand["t"]
    f, c = stand["f"] * size, (camera["cx"] * size, camera["cy"] * size)
    return np.c_[x[:, 0] / x[:, 2] * f + c[0], x[:, 1] / x[:, 2] * f + c[1], x[:, 2]], x


##### The model

class Model:
    def __init__(self):
        names = json.loads(get("https://api.github.com/repos/USC-ICT/ICT-FaceKit/git/trees/HEAD?recursive=1"))["tree"]
        names = sorted(n["path"].split("/")[-1][:-4] for n in names if n["path"].startswith("FaceXModel/") and n["path"].endswith(".obj"))
        kept = RAW / "ict-facekit.npz"
        text = get(MODEL + "generic_neutral_mesh.obj").decode()
        if not kept.exists():
            from concurrent.futures import ThreadPoolExecutor

            places = lambda t: np.array([line.split()[1:4] for line in t.splitlines() if line.startswith("v ")], np.float32)
            with ThreadPoolExecutor(8) as pool:
                shapes = dict(zip(names, pool.map(lambda n: places(get(f"{MODEL}{n}.obj").decode()), names)))
            np.savez(kept, **shapes)
        shapes = np.load(kept)
        self.mean = shapes["generic_neutral_mesh"].astype(float)
        self.people = np.stack([shapes[n] - self.mean for n in names if n.startswith("identity")])
        self.expressions = [n for n in names if not n.startswith(("identity", "generic"))]
        self.moves = np.stack([shapes[n] - self.mean for n in self.expressions])
        uv, tri, spots, part, self.materials = [], [], [], [], []
        for line in text.splitlines():
            if line.startswith("vt "):
                uv.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("usemtl"):
                self.materials.append(line.split()[1])
            elif line.startswith("f "):
                q = [[int(k) - 1 for k in x.split("/")[:2]] for x in line.split()[1:]]
                for i in range(1, len(q) - 1):
                    tri.append([q[0][0], q[i][0], q[i + 1][0]]), spots.append([q[0][1], q[i][1], q[i + 1][1]]), part.append(len(self.materials) - 1)
        self.uv, self.tri, self.spots, self.part = np.array(uv), np.array(tri), np.array(spots), np.array(part)
        self.used = [i for i, e in enumerate(self.expressions) if not e.startswith(("Pupil", "eyeLook"))]

    def of(self, name):
        return self.part == self.materials.index(name)

    @functools.cached_property
    def nose(self):
        """What no landmark shows, set by eye over the photos: the wings of his nose are narrower and hang lower, so that one hardly sees into it from the front."""
        x, y, z = self.mean.T
        bump = lambda at, size: np.exp(-(((np.abs(x) - at[0]) / size[0]) ** 2 + ((y - at[1]) / size[1]) ** 2 + ((z - at[2]) / size[2]) ** 2))
        out = np.zeros_like(self.mean)
        for at, size, move in NOSE:
            out += bump(at, size)[:, None] * move * np.c_[np.sign(x), np.ones_like(x), np.ones_like(x)]
        return out

    def face(self, person, expression):
        return self.mean + self.nose + np.tensordot(person, self.shapes[: len(person)], 1) + np.tensordot(expression, self.moves[self.used], 1)

    def expression(self, **share):
        return np.array([share.get(self.expressions[i], 0.0) for i in self.used])

    @functools.cached_property
    def skin(self):
        """The triangles of the face, the head and the neck."""
        return self.tri[self.of("M_Face") | self.of("M_BackHead")]

    def freer(self, places):
        """More shapes than the model's own: bumps over the face, broad and narrow ones, and the ears' places, sizes and turns. 1 is as much as is likely."""
        rows = []

        def spread(n):
            chosen, far = [0], np.linalg.norm(places - places[0], axis=1)
            while len(chosen) < n:
                chosen.append(int(np.argmax(far)))
                far = np.minimum(far, np.linalg.norm(places - places[chosen[-1]], axis=1))
            return places[chosen]

        for n, radius, height in ((24, 2.45, 0.20), (70, 1.12, 0.08)):
            for c in spread(n):
                bump = height * np.exp(-((self.mean - c) ** 2).sum(1) / (2 * radius**2))
                rows += [bump[:, None] * e for e in np.eye(3)]
        for s in (-1, 1):
            middle = np.array([s * 7.3, 0.9, 0.9])
            off = self.mean - middle
            near = np.clip(1.35 - np.linalg.norm(off / (2.2, 3.6, 3.0), axis=1), 0, 0.35) / 0.35 * np.clip((np.abs(self.mean[:, 0]) - 6.6) / 0.7, 0, 1)
            near = (near * near * (3 - 2 * near))[:, None]
            rows += [near * 0.15 * e for e in np.eye(3)] + [near * 0.055 * off * e for e in np.eye(3)] + [near * np.cross(0.07 * e, off) for e in np.eye(3)]
        self.shapes = np.concatenate([self.people, np.array(rows)])


##### The photos

def crops(folder: Path):
    """His head alone on each photo, at most 1400 pixels wide, and its camera: focal length and the picture's middle on the crop [px]."""
    pictures, cameras = {}, {}
    for name, (x, y, half, lens) in CROPS.items():
        whole = Image.open(folder / f"{name}.jpg").convert("RGB")
        w, h = whole.size
        r = int(half * w)
        x0, y0, size = int(x * w) - r, int(y * h) - r, 1.0
        cut = whole.crop((x0, y0, x0 + 2 * r, y0 + 2 * r))
        if 2 * r > 1400:
            size, cut = 1400 / (2 * r), cut.resize((1400, 1400), Image.LANCZOS)
        pictures[name], cameras[name] = np.asarray(cut), dict(f=lens / 35.9 * 5472 * size, cx=(w / 2 - x0) * size, cy=(h / 2 - y0) * size, known=True)
    whole = Image.open(folder / "77.jpg").convert("RGB")  # Close by, without his glasses, his right half
    (w, h), x0 = whole.size, int(0.47 * whole.size[0])
    cut = whole.crop((x0, 0, w, int(0.87 * h)))
    pictures["77"], cameras["77"] = np.asarray(cut.resize((int(cut.width * 0.6), int(cut.height * 0.6)), Image.LANCZOS)), dict(f=70 / 35.9 * 5472 * 0.6, cx=(w / 2 - x0) * 0.6, cy=h / 2 * 0.6, known=True)
    for name, box in OTHERS.items():
        whole = Image.open(next(folder.glob(f"{name}.*"))).convert("RGB")
        cut = whole.crop(box)
        size = 1000 / cut.width
        pictures[name], cameras[name] = np.asarray(cut.resize((1000, int(cut.height * size)), Image.LANCZOS)), dict(f=2200.0, cx=(whole.width / 2 - box[0]) * size, cy=(whole.height / 2 - box[1]) * size, known=False)
    return pictures, cameras


@functools.cache
def landmarker():
    from mediapipe.tasks.python import BaseOptions, vision

    path = RAW / "face_landmarker.task"
    if not path.exists():
        path.write_bytes(get(LANDMARKER))
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(str(path)), num_faces=3, min_face_detection_confidence=0.2, min_face_presence_confidence=0.2))


def landmarks(picture):
    """MediaPipe's first 468 of the widest face on a picture [px]; none if it finds no face."""
    import mediapipe

    h, w = picture.shape[:2]
    faces = landmarker().detect(mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=picture.copy())).face_landmarks
    faces = [np.array([(p.x * w, p.y * h) for p in f])[:468] for f in faces]
    return max(faces, key=lambda f: np.ptp(f[:, 0])) if faces else None


def marks_on(model):
    """Where on the model each of MediaPipe's landmarks lies, by showing it drawings of the model: a triangle's corners and their shares, and how sure it is [cm]."""
    from matplotlib.path import Path as Outline

    mean, rng = model.mean, np.random.default_rng(0)
    color = np.tile([205.0, 160, 140], (len(mean), 1))
    face = np.arange(len(mean)) < FACE
    color[Outline(mean[list(MOUTH), :2]).contains_points(mean[:, :2]) & face & (mean[:, 2] > mean[MOUTH[0], 2] - 1)] = (165, 80, 80)
    for brow in BROWS:
        p = mean[list(brow)]
        line = np.concatenate([np.linspace(p[i], p[i + 1], 30) for i in range(4)])
        color[:FACE][np.linalg.norm(mean[:FACE, None] - line[None], axis=2).min(1) < 0.38] = (45, 35, 30)
    shown = ~np.isin(model.part, [model.materials.index(m) for m in ("M_LacrimalFluid", "M_EyeBlend", "M_EyeOcclusion", "M_ScleraLeft", "M_ScleraRight")])
    tri, part, side = model.tri[shown], model.part[shown], 700
    of = lambda name: model.materials.index(name)
    found = {}
    for k in range(40):
        person, open_ = rng.normal(size=100) * 0.8 * (k > 0), k % 2
        v = mean + np.tensordot(person[:40], model.people[:40], 1)
        if open_:
            v = v + np.tensordot(model.expression(jawOpen=0.3, mouthSmile_L=0.6, mouthSmile_R=0.6, mouthUpperUp_L=0.4, mouthUpperUp_R=0.4), model.moves[model.used], 1)
        stand = dict(r=[rng.normal() * 0.08, rng.normal() * 0.2, rng.normal() * 0.05], t=np.array([0, 1.0, 75.0]), f=1100)
        p, x = on_picture(v, stand, dict(cx=side / 2, cy=side / 2))
        which, where, _ = raster(p, tri, side, side)
        n = (normals(x, tri)[tri[which]] * where[..., None]).sum(2)
        light = np.array([0.2, -0.5, -0.8]) / np.linalg.norm([0.2, -0.5, -0.8])
        lit = np.clip(n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9) @ light, 0, 1) * 0.65 + 0.4
        c, m = (color[tri[which]] * where[..., None]).sum(2), part[which]
        for name, tone in (("M_IrisLeft", (225, 222, 218)), ("M_IrisRight", (225, 222, 218)), ("M_Teeth", (235, 230, 215)), ("M_GumsTongue", (120, 50, 50)), ("M_EyeLashes", (30, 25, 25))):
            c[m == of(name)] = tone
        drawn = np.where(which[..., None] >= 0, c * lit[..., None], 120)
        for name in ("M_IrisLeft", "M_IrisRight"):  # An iris on each eye
            ball = np.unique(model.tri[model.of(name)])
            at = p[ball[np.argmax(mean[ball, 2])]]
            yy, xx = np.mgrid[:side, :side]
            drawn[(np.hypot(xx - at[0], yy - at[1]) < 0.6 / at[2] * 1100) & np.isin(m, [of("M_IrisLeft"), of("M_IrisRight")])] = (60, 40, 30)
        spots = landmarks(np.clip(drawn, 0, 255).astype(np.uint8))
        if spots is None:
            continue
        skin = (which >= 0) & (tri[which][..., 0] < FACE)
        for j, (a, b) in enumerate(spots.astype(int)):
            ys, xs = np.mgrid[max(b - 8, 0) : b + 9, max(a - 8, 0) : a + 9]
            ys, xs = np.minimum(ys, side - 1), np.minimum(xs, side - 1)
            far = np.where(skin[ys, xs], (ys - b) ** 2 + (xs - a) ** 2, 1e9)
            if far.min() < 1e9:
                i = np.unravel_index(np.argmin(far), far.shape)
                y, x_ = ys[i], xs[i]
                found.setdefault((j, open_), []).append((mean[tri[which[y, x_]]] * where[y, x_][:, None]).sum(0))
    tri = model.tri[model.of("M_Face")]
    middles = mean[tri].mean(1)
    corners, shares, unsure = np.zeros((468, 3), int), np.zeros((468, 3)), np.zeros(468)
    for j in range(468):
        p = np.array(found[j, 1] + ([] if j in LIPS else found[j, 0]))
        q = np.median(p, 0)
        unsure[j] = np.linalg.norm(p - q, axis=1).mean()
        best = 1e9
        for f in np.argsort(((middles - q) ** 2).sum(1))[:60]:
            a, b, c = mean[tri[f]]
            s = np.linalg.lstsq(np.c_[b - a, c - a], q - a, rcond=None)[0]
            w = np.clip([1 - s.sum(), *s], 0, 1)
            w /= w.sum()
            d = ((w @ mean[tri[f]] - q) ** 2).sum()
            if d < best:
                best, corners[j], shares[j] = d, tri[f], w
    return corners, shares, unsure


##### The fit

class Fit:
    """Gauss and Newton's steps for all unknowns at once. Errors count in hundredths of the distance between his eyes; far ones less (Cauchy)."""

    def __init__(self, model, seen, cameras, marks):
        self.model, self.cameras = model, cameras
        corners, self.shares, unsure = marks
        self.on = lambda a: (a[..., corners, :] * self.shares[..., None]).sum(-2)
        sure = 1 / np.maximum(unsure, 0.15)
        sure[sure < 1 / 0.6] *= 0.3
        sure[OVAL] *= 0.35
        self.sure = sure / sure.max()
        model.freer(model.mean[corners[:, 0]])
        # The marks by hand join the landmarks
        mean = model.mean
        skin = np.arange(len(mean)) < HEAD

        def ear(s, name):
            z, y = EAR[name]
            k = np.where((mean[:, 0] * s > 5.5) & skin & (np.abs(mean[:, 1]) < 6) & (np.abs(mean[:, 2]) < 4))[0]
            d = np.hypot(mean[k, 2] - z, mean[k, 1] - y)
            near = k[d < d.min() + 0.12]
            return near[np.argmax(np.abs(mean[near, 0]))]

        under = np.where((np.abs(mean[:, 0]) < 0.25) & (np.arange(len(mean)) < FACE) & (mean[:, 1] < -5) & (mean[:, 1] > -9.5))[0]
        named = {"tip": np.argmax(mean[:FACE, 2]), "chin": under[np.argmax(mean[under, 2])], "menton": MENTON, "mouthR": MOUTH[0], "mouthL": MOUTH[6], "brow endR": BROWS[0][0], "browR": BROWS[0][2], "brow endL": BROWS[1][4]}
        vertex = lambda m: ear(1 if m[0] == "l" else -1, m.split()[1]) if isinstance(m, str) and m not in named else named[m] if isinstance(m, str) else corners[m][np.argmax(self.shares[m])]
        at = {m: int(vertex(m)) for marks_ in MARKS.values() for m in marks_}
        self.vertices = sorted(set(at.values()))
        place = {v: 468 + i for i, v in enumerate(self.vertices)}
        join = lambda a: np.concatenate([self.on(a), a[..., self.vertices, :]], -2)
        self.points, self.shapes, self.moves = join(mean), join(model.shapes), join(model.moves[model.used])
        self.spots, self.weights = {}, {}
        for n in cameras:
            spots, w = np.zeros((468 + len(place), 2)), np.zeros(468 + len(place))
            if seen.get(n) is not None:
                spots[:468], w[:468] = seen[n], 1
            for m, xy in MARKS.get(n, {}).items():
                spots[place[at[m]]], w[place[at[m]]] = xy, 12 if n in MARKED else 3
            self.spots[n], self.weights[n] = spots, w
        # Each contour: places along it, and the way out. On the model it may be anywhere on the jaw and the cheeks, not on the neck and the ears
        self.contours = {}
        from scipy.interpolate import splev, splprep

        for n, c in CONTOURS.items():
            q = np.array(c, float).reshape(-1, 2)
            line, _ = splprep(q.T, s=9 * len(q))
            u = np.linspace(0, 1, 36)
            p, d = np.array(splev(u, line)).T, np.array(splev(u, line, der=1)).T
            out = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1, keepdims=True)
            self.contours[n] = (p, out * np.where(((p - p.mean(0)) * out).sum(1) < 0, -1, 1)[:, None])
        x, y, z = mean.T
        jaw = np.where((np.arange(len(mean)) < FACE) & (y > -8.0 + 0.365 * (10.4 - z)) & (y < 2.2) & (np.abs(x) < 7.6) & ~((np.abs(x) > 6.6) & (z < 2.2) & (y > -2.5)))[0]
        self.jaw = mean[jaw], model.shapes[:, jaw], model.moves[model.used][:, jaw]
        self.person, self.stands, self.errors = np.zeros(len(model.shapes)), {}, {}

    def stand(self, n, r, f, between, like=None):
        """A first guess: the head's turn, and how far apart the eyes are [px]."""
        c, w = self.cameras[n], self.weights[n]
        middle = self.spots[n][w > 0].mean(0)
        z = 6.3 * f / between
        self.stands[n] = dict(r=np.array(r, float), t=np.array([*((middle - (c["cx"], c["cy"])) / f * z), z]), f=f, e=np.zeros(len(self.moves)) if like is None else self.stands[like]["e"].copy(), between=between)

    def step(self, names, shapes, tight=0.5, pose_only=False, loose=0.02, contours=True):
        """`shapes`: how many of the head's are free; `tight`: what it costs to be unlike others; `loose`: how far off a landmark is thought to be."""
        ne, count = len(self.moves), 0 if pose_only else shapes
        own = 7 + (0 if pose_only else ne)  # Turn, place, log of the focal length, expression
        total = count + own * len(names)
        left, right = np.zeros((total, total)), np.zeros(total)
        base = self.points + np.tensordot(self.person, self.shapes, 1)
        sure = np.r_[self.sure, np.ones(len(self.vertices))]
        for k, n in enumerate(names):
            s, c = self.stands[n], self.cameras[n]
            turn, scale = turned(s["r"]), 1 / (loose * s["between"])
            rows = []

            def add(v, head, move, project, weight, error):
                """Places on the head, how each unknown moves them, which ways over the picture count (places, ways, 2), weights, and errors along those ways [px]."""
                y = v @ turn.T
                x = y + s["t"]
                z = x[:, 2]
                d = np.zeros((len(v), 2, 3))
                d[:, 0, 0] = d[:, 1, 1] = s["f"] / z
                d[:, :, 2] = -s["f"] * x[:, :2] / z[:, None] ** 2
                d = project @ d
                about = np.zeros((len(v), 3, 3))
                about[:, 0, 1], about[:, 0, 2], about[:, 1, 0], about[:, 1, 2], about[:, 2, 0], about[:, 2, 1] = y[:, 2], -y[:, 1], -y[:, 2], y[:, 0], y[:, 1], -y[:, 0]
                j = np.zeros((*d.shape[:2], count + own))
                if count:
                    j[:, :, :count] = np.einsum("pab,ipb->pai", d, head[:count] @ turn.T)
                j[:, :, count : count + 3], j[:, :, count + 3 : count + 6] = d @ about, d * 10
                if not c["known"] and not pose_only:
                    j[:, :, count + 6] = (project @ (x[:, :2] / z[:, None] * s["f"] * 0.1)[..., None])[..., 0]
                if not pose_only:
                    j[:, :, count + 7 :] = np.einsum("pab,ipb->pai", d, move @ turn.T)
                rows.append(((j * (weight * scale)[:, None, None]).reshape(-1, count + own), (error * (weight * scale)[:, None]).ravel()))

            v = base + np.tensordot(s["e"], self.moves, 1)
            p, _ = on_picture(v, s, c)
            error = p[:, :2] - self.spots[n]
            w, aside = sure * self.weights[n], s["r"][1]
            if n == "77":  # Beyond the picture's edge nothing is measured
                w = w * (self.spots[n][:, 0] < 1120) * (self.spots[n][:, 0] > 0)
            if n not in MARKED and abs(aside) > 0.15:  # What the turned head hides counts less
                hidden = np.clip(1 + 2.2 * np.sign(v[:, 0]) * np.sin(aside), 0.1, 1)
                hidden[468:] = 1
                w = w * np.where(np.abs(v[:, 0]) > 1.5, hidden, 1)
            w[OVAL] *= max(0.1, 1 - 2 * abs(aside)) * (1 if pose_only or not contours else 0 if n in self.contours else 0.25)
            self.errors[n] = error / s["between"]
            add(v, self.shapes, self.moves, np.broadcast_to(np.eye(2), (len(v), 2, 2)), w / np.sqrt(1 + (np.linalg.norm(error, axis=1) * scale / 3) ** 2), error)
            if contours and not pose_only and n in self.contours:
                q, out = self.contours[n]
                mean, head, move = self.jaw
                v = mean + np.tensordot(self.person, head, 1) + np.tensordot(s["e"], move, 1)
                p, _ = on_picture(v, s, c)
                off = p[None, :, :2] - q[:, None]
                beyond = (off * out[:, None]).sum(-1)
                beside = np.abs(off[..., 0] * out[:, None, 1] - off[..., 1] * out[:, None, 0])
                beyond = np.where(beside < 0.05 * s["between"], beyond, -1e9)
                i = beyond.argmax(1)  # What of the jaw is farthest out there
                e = beyond[np.arange(len(q)), i]
                self.errors[n, "contour"] = e / s["between"]
                add(v[i], head[:, i], move[:, i], out[:, None], 2.2 / np.sqrt(1 + (e * scale / 4) ** 2), e[:, None])
            at = np.r_[np.arange(count), count + k * own + np.arange(own)]
            for j, e in rows:
                left[np.ix_(at, at)] += j.T @ j / 4.68
                right[at] -= j.T @ e / 4.68
            o = count + k * own
            left[range(o, o + 6), range(o, o + 6)] += 1e-6
            left[o + 6, o + 6] += 5
            right[o + 6] -= 10 * np.log(s["f"] / c["f"])
            if not pose_only:  # An expression is rather none, and never less than none or more than all
                i, e = np.arange(o + 7, o + own), s["e"]
                wrong = (e < 0) * 400 + (e > 1) * 100
                left[i, i] += 0.5 + wrong
                right[i] -= 0.5 * e + wrong * (e - (e > 1))
        r = tight * len(names) * 0.25
        left[range(count), range(count)] += r
        right[:count] -= r * self.person[:count]
        d = np.linalg.solve(left + 1e-9 * np.eye(total), right)
        d *= min(1, 3 / max(1e-9, np.abs(d).max()))
        for k, n in enumerate(names):
            s, o = self.stands[n], count + k * own
            s["r"] = cv2.Rodrigues(cv2.Rodrigues(d[o : o + 3])[0] @ cv2.Rodrigues(s["r"])[0])[0][:, 0]
            s["t"] = s["t"] + d[o + 3 : o + 6] * 10
            if not pose_only:
                s["f"], s["e"] = s["f"] * np.exp(d[o + 6] * 0.1), s["e"] + d[o + 7 : o + own]
        self.person[:count] += d[:count]

    def run(self):
        faces = [n for n in self.cameras if n not in MARKED]
        for n in faces:
            q = self.spots[n]
            self.stand(n, np.zeros(3), self.cameras[n]["f"], np.linalg.norm(q[[33, 133]].mean(0) - q[[263, 362]].mean(0)))
            for _ in range(30):
                self.step([n], 0, pose_only=True, loose=0.06)
        later = self.weights  # The model's broad shapes by the landmarks alone, and only then all that is known: else it ends in a worse place
        self.weights = {n: np.r_[w[:468], np.zeros(len(w) - 468)] for n, w in later.items()}
        for _ in range(25):
            self.step(faces, 80, 0.9, contours=False)
        self.weights = later
        self.stand("16", (0.1, -1.25, 0.2), self.cameras["16"]["f"], 470.0, "109")
        self.stand("86", (0.1, 1.3, 0.0), self.cameras["86"]["f"], 250.0, "92")
        for _ in range(40):
            self.step([*faces, *MARKED], len(self.shapes))
        self.say(faces)

    def say(self, faces):
        """How far off it is, over the distance between his eyes. MediaPipe only guesses at the brow up to the hair and at the outline, so those are left out."""
        seen = (self.on(self.model.mean)[:, 1] < 5.2) & (self.sure > 0.25)
        seen[OVAL] = False
        for n in faces:
            e = np.linalg.norm(self.errors[n][:468][seen], axis=1)
            contour = self.errors.get((n, "contour"))
            print(f"photo {n}: landmarks off by {100 * np.median(e):.1f}% (half of them), {100 * e.mean():.1f}% (mean)" + ("" if contour is None else f"; the jaw's contour by {100 * np.sqrt((contour**2).mean()):.1f}% (rms)"))


##### His calm head

def calm_expression(model, person, stands):
    names = [model.expressions[i] for i in model.used]
    e = {n: LESS * x for n, x in zip(names, stands[CALM]["e"])}
    other = {n: n[:-1] + "RL"[n[-1] == "R"] if n[-2] == "_" else n for n in names}
    e = {n: 0.5 * (x + e[other[n]]) for n, x in e.items()} | dict(jawLeft=0, jawRight=0, jawForward=0, mouthLeft=0, mouthRight=0) | OPEN  # The jaw forward is the fit's guess: one sees none from the front
    # His lips touch: as far as his jaw has to be up for it
    gap = lambda jaw: np.subtract(*model.face(person, model.expression(**e | dict(jawOpen=jaw)))[list(LIPS_MEET), 1]) + 0.03
    low, high = -0.3, 0.3
    for _ in range(20):
        middle = (low + high) / 2
        low, high = (low, middle) if gap(middle) > 0 else (middle, high)
    return e | dict(jawOpen=low)


def calm(model, person, stands):
    """The head as the simulator has it: see the top of this file."""
    from scipy.spatial import cKDTree

    mean = model.mean
    expression = calm_expression(model, person, stands)
    v = model.face(person, model.expression(**expression))
    # The photos say less of depth than of the other two ways: there left and right go more than halfway together, as does the nose; in the face they stay his own
    other = v[cKDTree(mean * (-1, 1, 1)).query(mean)[1]] * (-1, 1, 1)
    nose = np.exp(-((mean[:, 0] / 1.6) ** 2 + ((mean[:, 1] - 0.6) / 2.2) ** 2)) * (mean[:, 2] > 9)
    share = np.c_[np.repeat((0.2 + 0.45 * nose)[:, None], 2, 1), np.full(len(v), 0.6)]
    v = v + share * 0.5 * (other - v)
    # The wings of his nose run softly into the cheeks, without the model's sharp creases
    wings = np.exp(-(((np.abs(mean[:, 0]) - 1.75) / 0.75) ** 2 + ((mean[:, 1] + 0.75) / 1.0) ** 2)) * (mean[:, 2] > 9) * (np.arange(len(mean)) < FACE)
    face = model.tri[model.of("M_Face")]
    for _ in range(14):
        sums, count = np.zeros_like(v), np.zeros(len(v))
        for i, j in ((0, 1), (1, 2), (2, 0)):
            np.add.at(sums, face[:, i], v[face[:, j]]), np.add.at(count, face[:, i], 1)
        v = np.where((count > 0)[:, None], v + 0.5 * wings[:, None] * (sums / np.maximum(count, 1)[:, None] - v), v)
    eyes = []
    for name in ("M_ScleraLeft", "M_ScleraRight"):  # Balls, with half of the cornea's bulge
        i = np.unique(model.tri[model.of(name)])
        s = v[i]
        back = s[:, 2] < np.percentile(s[:, 2], 70)
        x = np.linalg.lstsq(np.c_[2 * s, np.ones(len(s))][back], (s[back] ** 2).sum(1), rcond=None)[0]
        middle, r = x[:3], np.sqrt(x[3] + x[:3] @ x[:3])
        d = np.linalg.norm(s - middle, axis=1)
        v[i] = middle + (s - middle) / d[:, None] * (r + 0.45 * np.clip(d - r, 0, 1))[:, None]
        eyes.append((middle, r))
    # Level: the line from the ears' tragus to the eye sockets' lower rims; and straight ahead
    near = lambda p: int(np.argmin(np.linalg.norm(mean - p, axis=1)))
    tragus = (v[near((7.3, 0.3, 1.25))] + v[near((-7.3, 0.3, 1.25))]) / 2
    rim = (v[near((-3.05, 1.35, 9.75))] + v[near((3.05, 1.35, 9.75))]) / 2
    a = np.arctan2(rim[1] - tragus[1], rim[2] - tragus[2]) - np.radians(1.5)
    b = -np.arctan2(eyes[0][0][2] - eyes[1][0][2], eyes[0][0][0] - eyes[1][0][0])
    level = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ np.array([[np.cos(b), 0, -np.sin(b)], [0, 1, 0], [np.sin(b), 0, np.cos(b)]])
    ours = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0.0]]) @ level
    middle = (eyes[0][0] + eyes[1][0]) / 2
    size = APART / np.linalg.norm(eyes[0][0] - eyes[1][0])
    place = lambda p: (p - middle) @ ours.T * size
    blink = (model.moves[model.expressions.index("eyeBlink_L")] + model.moves[model.expressions.index("eyeBlink_R")]) @ ours.T * size
    return place(v), blink * (1 - np.mean([expression["eyeBlink_L"], expression["eyeBlink_R"]])), np.array([place(m) for m, _ in eyes]), np.array([r for _, r in eyes]) * size


def fitted(folder: Path):
    """The model, the photos' crops and cameras, his shape, and how he stands on each."""
    RAW.mkdir(exist_ok=True)
    model = Model()
    pictures, cameras = crops(folder)
    kept = RAW / "pilot-marks.npz"
    if not kept.exists():
        np.savez(kept, *marks_on(model))
    marks = [*np.load(kept).values()]
    kept = RAW / "pilot-fit.npy"
    if kept.exists():
        model.freer(model.mean[marks[0][:, 0]])
        return model, pictures, cameras, *np.load(kept, allow_pickle=True)
    fit = Fit(model, {n: landmarks(p) for n, p in pictures.items() if n not in MARKED}, cameras, marks)
    fit.run()
    np.save(kept, np.array([fit.person, fit.stands], object), allow_pickle=True)
    return model, pictures, cameras, fit.person, fit.stands


if __name__ == "__main__":
    model, _, _, person, stands = fitted(Path(sys.argv[1]))
    place, blink, eyes, radii = calm(model, person, stands)
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / "pilot-head.npz", v=place, blink=blink, eyes=eyes, r=radii, F=model.tri, T=model.spots, M=model.part, vt=model.uv, mats=model.materials, rest=model.mean)
    print("his head: crown", place[:HEAD, 2].max().round(3), "chin", place[MENTON, 2].round(3), "width", np.ptp(place[:HEAD][np.abs(place[:HEAD, 2] - 0.03) < 0.01][:, 0]).round(3), "m")
