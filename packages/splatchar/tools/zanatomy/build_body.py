# SPDX-License-Identifier: GPL-3.0-or-later
"""Build splatchar's full-body anatomy data from Z-Anatomy, retargeted onto MHR's neutral body.

    python tools/zanatomy/build_body.py zanatomy_dump.npz src/splatchar/data/mhr_neutral.json \
        src/splatchar/data/zanatomy_mhr.json

The dump comes from ``dump_blend.py`` (Blender's Python). Needs numpy and scipy.

1. Landmarks: Z-Anatomy joint centres (joint capsules, bone ends) for every MHR joint
   that carries anatomy. MHR's spine, neck and head joints are not anatomical, so those
   are placed in Z-Anatomy the way MHR places them: at the same share of the height
   between hips, shoulders and eyes, and of the depth between belly and back.
2. Retarget: each body segment maps Z-Anatomy to MHR with a rotation (slerped along the
   segment, so the forearm can twist), its length ratio along the bone and the height
   ratio across it. Points blend between nearby segments of their own body region.
   Limb axes are re-centred so limbs sit in their skin the way MHR's do.
3. Shapes: every bone, muscle and organ mesh becomes round-cone chains: the mesh is
   cut into slices by geodesic distance from its origin to its insertion attachment
   areas (Z-Anatomy's "Muscular insertions"), each slice gives a centre and a radius,
   and wide flat slices split side by side into several strands.
4. Joints: an attachment's bone decides the MHR joint a muscle end rides on; via points
   ride on the nearest bone. A muscle whose ends ride on one joint is passive tissue.

Z-Anatomy (https://github.com/Z-Anatomy/Models-of-human-anatomy) is CC BY-SA 4.0, based on
BodyParts3D (c) The Database Center for Life Science, CC BY-SA 2.1 JP; the output is
CC BY-SA 4.0 too. Its non-commercial parts (internal ear, kidney) are never read.
"""

import json
import re
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

D = META = NAMES = IDX = None
MJ = MPOS = MPTS = MFACES = MBIND = None


def load(dump, mhr_json):
    global D, META, NAMES, IDX, MJ, MPOS, MPTS, MFACES, MBIND
    D = np.load(dump)
    META = D["meta"]
    NAMES = [str(r[1]) for r in META]
    IDX = {n: i for i, n in enumerate(NAMES)}
    with open(mhr_json) as f:
        m = json.load(f)
    MJ = list(m["joints"])
    MBIND = {}
    for i, j in enumerate(MJ):
        b = np.eye(4)
        b[:3] = np.array(m["bind"][i])
        MBIND[j] = b
    MPOS = {j: MBIND[j][:3, 3] for j in MJ}
    MPTS = np.array(m["points"])
    MFACES = np.array(m["faces"])


def V(name):
    return D[f"v{IDX[name]}"].astype(np.float64)


def T(name):
    return D[f"t{IDX[name]}"]


def side_of(name):
    m = re.search(r"\.([lr])$", name)
    return m.group(1) if m else None


def pca(v):
    c = v.mean(0)
    u, s, vt = np.linalg.svd(v - c, full_matrices=False)
    return c, vt, s / np.sqrt(len(v))


def ends(v, toward):
    """Axis end points of a bone (proximal = the one nearer `toward`)."""
    c, ax, _ = pca(v)
    a = ax[0]
    t = (v - c) @ a
    p0, p1 = c + a * t.min(), c + a * t.max()
    if np.linalg.norm(p0 - toward) > np.linalg.norm(p1 - toward):
        p0, p1 = p1, p0
    return p0, p1


SIDE = {"l": 1.0, "r": -1.0}
FINGERS = {"index": "second", "middle": "third", "ring": "fourth", "pinky": "fifth"}


def _centre(name):
    return V(name).mean(0)


def za_landmarks():
    L = {}
    for s in "lr":
        L[f"{s}_upleg"] = _centre(f"Articular capsule of hip joint.{s}")
        L[f"{s}_lowleg"] = _centre(f"Articular capsule of knee joint.{s}")
        tib, fib = V(f"Tibia.{s}"), V(f"Fibula.{s}")
        med = tib[np.argsort(tib[:, 2])[:30]].mean(0)
        lat = fib[np.argsort(fib[:, 2])[:30]].mean(0)
        L[f"{s}_talocrural"] = 0.5 * (med + lat) + np.array([0, 0, 0.01])
        L[f"{s}_foot"] = L[f"{s}_talocrural"]
        L[f"{s}_subtalar"] = V(f"Talus.{s}").mean(0) - np.array([0, 0, 0.012])
        L[f"{s}_transversetarsal"] = 0.5 * (V(f"Navicular bone.{s}").mean(0) + V(f"Cuboid bone.{s}").mean(0))
        L[f"{s}_ball"] = _centre(f"Articular capsules of metatarsophalangeal joints.{s}")
        toe = V(f"Distal phalanx of second finger of foot.{s}")
        L[f"{s}_toe_end"] = toe[np.argmin(toe[:, 1])]
        L[f"{s}_clavicle"] = _centre(f"Articular capsule of sternoclavicular joint.{s}")
        L[f"{s}_uparm"] = _centre(f"Articular capsule of glenohumeral joint.{s}")
        L[f"{s}_lowarm"] = _centre(f"Articular capsule of elbow joint.{s}")
        L[f"{s}_wrist"] = _centre(f"Articular capsule of radiocarpal joint.{s}")
        L[f"{s}_wrist_twist"] = L[f"{s}_wrist"]
        w = L[f"{s}_wrist"]
        for f, num in FINGERS.items():
            prox = V(f"Proximal phalanx of {num} finger of hand.{s}")
            mid = V(f"Middle phalanx of {num} finger of hand.{s}")
            dist = V(f"Distal phalanx of {num} finger of hand.{s}")
            meta = V(f"{num.capitalize()} metacarpal bone.{s}")
            m0, m1 = ends(meta, w)
            p0, p1 = ends(prox, w)
            q0, q1 = ends(mid, w)
            r0, r1 = ends(dist, w)
            L[f"{s}_{f}1"] = 0.5 * (m1 + p0)
            L[f"{s}_{f}2"] = 0.5 * (p1 + q0)
            L[f"{s}_{f}3"] = 0.5 * (q1 + r0)
            L[f"{s}_{f}_null"] = r1
            if f == "pinky":
                L[f"{s}_pinky0"] = m0
        meta = V(f"First metacarpal bone.{s}")
        prox = V(f"Proximal phalanx of first finger of hand.{s}")
        dist = V(f"Distal phalanx of first finger of hand.{s}")
        m0, m1 = ends(meta, w)
        p0, p1 = ends(prox, w)
        r0, r1 = ends(dist, w)
        L[f"{s}_thumb1"] = m0
        L[f"{s}_thumb0"] = 0.5 * (w + m0)
        L[f"{s}_thumb2"] = 0.5 * (m1 + p0)
        L[f"{s}_thumb3"] = 0.5 * (p1 + r0)
        L[f"{s}_thumb_null"] = r1
        sc = V(f"Sclera.{s}")
        L[f"{s}_eye"] = sc.mean(0)
        L[f"{s}_eye_null"] = sc[np.argmin(sc[:, 1])]
    hipmid = 0.5 * (L["l_upleg"] + L["r_upleg"])
    L["hipmid"] = hipmid
    # skull
    skull = np.vstack([V(n) for n in ["Frontal bone", "Parietal bone.l", "Parietal bone.r", "Occipital bone"]])
    L["c_head_null"] = np.array([0.0, skull[np.argmax(skull[:, 2])][1], skull[:, 2].max()])
    atlas = V("Atlas (C1)")
    L["c_head"] = np.array([0.0, atlas.mean(0)[1], atlas[:, 2].max() + 0.005])
    tmj = (
        0.5
        * (
            V("Articular capsule of temporomandibular joint.l").mean(0)
            + V("Articular capsule of temporomandibular joint.r").mean(0)
        )
        if "Articular capsule of temporomandibular joint.l" in IDX
        else None
    )
    man = V("Mandible")
    if tmj is None:
        tmj = np.array([0.0, man[man[:, 2] > man[:, 2].max() - 0.01].mean(0)[1], man[:, 2].max() - 0.005])
    L["c_jaw"] = np.array([0.0, tmj[1], tmj[2]])
    chin = man[np.abs(man[:, 0]) < 0.01]
    L["c_jaw_null"] = chin[np.argmin(chin[:, 1] + 0.3 * chin[:, 2])]
    return L


def za_skin():
    return np.vstack([V(n) for n in NAMES if META[IDX[n]][0] == "skin"])


def _front_back(pts, z, band=0.03, half=0.08):
    sel = pts[(np.abs(pts[:, 2] - z) < band) & (np.abs(pts[:, 0]) < half)]
    return sel[:, 1].min(), sel[:, 1].max()


def torso_landmarks(L):
    """ZA positions for MHR's root, spine, neck and head joints, placed like MHR places them
    between the hips, the shoulders and the eyes, and between the front and back of the body."""
    skin = za_skin()
    zh_m, zs_m = MPOS["l_upleg"][2], MPOS["l_clavicle"][2]
    ze_m = MPOS["l_eye"][2]
    zh_a, zs_a, ze_a = L["l_upleg"][2], L["l_clavicle"][2], L["l_eye"][2]
    out = {}
    for j in ["root", "c_spine0", "c_spine1", "c_spine2", "c_spine3", "c_neck", "c_head"]:
        z = MPOS[j][2]
        if z <= zs_m:
            za_ = zh_a + (z - zh_m) / (zs_m - zh_m) * (zs_a - zh_a)
        else:
            za_ = zs_a + (z - zs_m) / (ze_m - zs_m) * (ze_a - zs_a)
        f_m, b_m = _front_back(MPTS, z)
        f_a, b_a = _front_back(skin, za_)
        phi = (MPOS[j][1] - f_m) / (b_m - f_m)
        out[j] = np.array([0.0, f_a + phi * (b_a - f_a), za_])
    return out


FING = ["index", "middle", "ring", "pinky"]


def seg_list():
    S = []  # (a, b, class)
    S += [
        ("root", "c_spine0", "torso"),
        ("c_spine0", "c_spine1", "torso"),
        ("c_spine1", "c_spine2", "torso"),
        ("c_spine2", "c_spine3", "torso"),
        ("c_spine3", "c_neck", "torso"),
        ("c_neck", "c_head", "neck"),
        ("c_head", "c_head_null", "head"),
        ("c_jaw", "c_jaw_null", "head"),
    ]
    for s in "lr":
        S += [
            ("c_spine3", f"{s}_clavicle", "torso"),
            ("root", f"{s}_upleg", "torso"),
            (f"{s}_clavicle", f"{s}_uparm", f"arm_{s}"),
            (f"{s}_uparm", f"{s}_lowarm", f"arm_{s}"),
            (f"{s}_lowarm", f"{s}_wrist", f"arm_{s}"),
            (f"{s}_wrist", f"{s}_middle1", f"arm_{s}"),
            (f"{s}_wrist", f"{s}_index1", f"arm_{s}"),
            (f"{s}_wrist", f"{s}_ring1", f"arm_{s}"),
            (f"{s}_wrist", f"{s}_pinky0", f"arm_{s}"),
            (f"{s}_pinky0", f"{s}_pinky1", f"arm_{s}"),
            (f"{s}_wrist", f"{s}_thumb0", f"arm_{s}"),
            (f"{s}_thumb0", f"{s}_thumb1", f"arm_{s}"),
            (f"{s}_thumb1", f"{s}_thumb2", f"arm_{s}"),
            (f"{s}_thumb2", f"{s}_thumb3", f"arm_{s}"),
            (f"{s}_thumb3", f"{s}_thumb_null", f"arm_{s}"),
            (f"{s}_upleg", f"{s}_lowleg", f"leg_{s}"),
            (f"{s}_lowleg", f"{s}_talocrural", f"leg_{s}"),
            (f"{s}_talocrural", f"{s}_transversetarsal", f"leg_{s}"),
            (f"{s}_transversetarsal", f"{s}_ball", f"leg_{s}"),
            (f"{s}_ball", f"{s}_toe_end", f"leg_{s}"),
        ]
        for f in FING:
            S += [
                (f"{s}_{f}1", f"{s}_{f}2", f"arm_{s}"),
                (f"{s}_{f}2", f"{s}_{f}3", f"arm_{s}"),
                (f"{s}_{f}3", f"{s}_{f}_null", f"arm_{s}"),
            ]
    return S


CLASS_OF_JOINT = {
    "root": {"torso", "leg_l", "leg_r"},
    "c_neck": {"torso", "neck", "head"},
    "c_head": {"neck", "head"},
    "c_jaw": {"head"},
}


def joint_classes(j):
    if j in CLASS_OF_JOINT:
        return CLASS_OF_JOINT[j]
    if j.startswith("c_spine"):
        return {"torso"}
    s = j[0]
    if "clavicle" in j:
        return {"torso", f"arm_{s}"}
    if any(k in j for k in ["arm", "wrist", "thumb", "index", "middle", "ring", "pinky"]):
        return {f"arm_{s}"}
    if any(k in j for k in ["leg", "foot", "talo", "subtalar", "tarsal", "ball", "toe"]):
        return {f"leg_{s}"}
    if "eye" in j:
        return {"head"}
    raise KeyError(j)


def _frame(d, r):
    d = d / np.linalg.norm(d)
    r = r - d * (r @ d)
    r = r / np.linalg.norm(r)
    return np.stack([d, r, np.cross(d, r)], 1)


HEAD_JOINTS = ("c_head", "c_head_null", "c_jaw", "c_jaw_null", "l_eye", "r_eye", "l_eye_null", "r_eye_null")


def similarity(src, dst):
    """Least-squares similarity (Umeyama): dst ~ s * R @ src + t."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    d = np.sign(np.linalg.det(U @ Vt))
    E = np.diag([1, 1, d])
    R = U @ E @ Vt
    s = np.trace(np.diag(S) @ E) / (a * a).sum(1).mean()
    return s, R, md - s * R @ ms


def head_landmarks(L):
    """MHR's head, jaw and eye joints carried into Z-Anatomy by one similarity fitted on the eyes,
    the chin and the top of the head (MHR's jaw pivot is lower than the real TMJ: keep MHR's)."""
    src = np.array([L["l_eye"], L["r_eye"], L["c_jaw_null"], L["c_head_null"]])
    dst = np.array([MPOS["l_eye"], MPOS["r_eye"], MPOS["c_jaw_null"], MPOS["c_head_null"]])
    s, R, t = similarity(src, dst)
    return {j: R.T @ (MPOS[j] - t) / s for j in HEAD_JOINTS}


class Retarget:
    def __init__(self, center=True):
        L = za_landmarks()
        L.update(torso_landmarks(L))
        L.update(head_landmarks(L))
        self._build(L)
        for _ in range(2 if center else 0):
            sh = center_limbs(self)
            for j, d in sh.items():
                L[j] = L[j] + d
                if j.endswith("talocrural"):
                    L[j.replace("talocrural", "foot")] = L[j]
                if j.endswith("wrist"):
                    L[j + "_twist"] = L[j]
            self._build(L)

    def _build(self, L):
        P = dict(MPOS)
        for s, sx in (("l", 1), ("r", -1)):
            foot = MPTS[(MPTS[:, 0] * sx > 0.05) & (MPTS[:, 2] < 0.06)]
            P[f"{s}_toe_end"] = foot[np.argmin(foot[:, 1])]
        self.L, self.P = L, P
        skin = za_skin()
        self.s = (MPTS[:, 2].max()) / (skin[:, 2].max())
        refs = {}
        for name, X in (("za", L), ("mhr", P)):
            for s in "lr":
                u = X[f"{s}_lowarm"] - X[f"{s}_uparm"]
                f = X[f"{s}_wrist"] - X[f"{s}_lowarm"]
                front = np.cross(u, [0, -1.0, 0])
                if name == "mhr":
                    e = np.cross(u, f)
                else:
                    hum = V(f"Humerus.{s}")
                    lo = hum[hum[:, 2] < hum[:, 2].min() + 0.04]
                    e = lo[np.argmax(lo[:, 0])] - lo[np.argmin(lo[:, 0])]
                e = e / np.linalg.norm(e) * np.sign(e @ front)
                refs[name, f"elbow_{s}"] = e
                h = X[f"{s}_index1"] - X[f"{s}_pinky1"]
                refs[name, f"hand_{s}"] = h / np.linalg.norm(h)
        self.refs = refs
        self.segs = []
        for a, b, cls in seg_list():
            ends = []
            for end in (a, b):
                RR = []
                for name, X in (("za", L), ("mhr", P)):
                    d = X[b] - X[a]
                    r = self._ref(name, a, b, end, d)
                    RR.append(_frame(d, r))
                ends.append(RR[1] @ RR[0].T)
            rots = Rotation.from_matrix(np.stack(ends))
            self.segs.append(dict(a=a, b=b, cls=cls, La=L[a], Lb=L[b], Pa=P[a], Pb=P[b], slerp=Slerp([0, 1], rots)))

    def _ref(self, name, a, b, end, d):
        s = a[0] if a[1] == "_" else (b[0] if b[1] == "_" else None)
        arm = s and any(k in a + b for k in ["uparm", "lowarm"]) and "clavicle" not in a
        hand = s and any(k in a for k in ["wrist", "thumb", "index", "middle", "ring", "pinky"])
        if arm:
            if "lowarm" in a and end == b:
                return self.refs[name, f"hand_{s}"]
            return self.refs[name, f"elbow_{s}"]
        if hand:
            return self.refs[name, f"hand_{s}"]
        dn = d / np.linalg.norm(d)
        return np.array([0, 0, 1.0]) if abs(dn[1]) > 0.75 else np.array([0, -1.0, 0])

    def seg_map(self, seg, p):
        ab = seg["Lb"] - seg["La"]
        t = np.clip((p - seg["La"]) @ ab / (ab @ ab), 0, 1)
        q = seg["La"] + t[:, None] * ab
        perp = p - q
        R = seg["slerp"](t).as_matrix()
        out = seg["Pa"] + t[:, None] * (seg["Pb"] - seg["Pa"]) + self.s * np.einsum("nij,nj->ni", R, perp)
        return out, np.linalg.norm(perp, axis=1)

    def map(self, p, classes, sigma=0.015):
        p = np.atleast_2d(np.asarray(p, np.float64))
        segs = [
            s
            for s in self.segs
            if s["cls"] in classes or (s["cls"] == "neck" and ("torso" in classes or "head" in classes))
        ]
        outs, ds = zip(*(self.seg_map(s, p) for s in segs), strict=True)
        ds = np.stack(ds, 1)
        w = np.exp(-(ds - ds.min(1, keepdims=True)) / sigma)
        w /= w.sum(1, keepdims=True)
        return np.einsum("ns,nsk->nk", w, np.stack(outs, 1))

    def build_correction(self, reach=0.05, sigma=0.02):
        """A smooth field that pulls anatomy in where the retargeted Z-Anatomy skin still sits
        outside MHR's skin. Its pull fades to nothing `reach` under the skin; where Z-Anatomy is
        thinner than MHR nothing moves (the fat layer fills that)."""
        pts, vec = [], []
        surf = MhrSurface()
        for n in NAMES:
            if META[IDX[n]][0] != "skin":
                continue
            m = self.map(V(n), skin_classes(n))
            d, i = surf.tree.query(m)
            sgn = np.sign(np.einsum("ij,ij->i", m - surf.pts[i], surf.nrm[i]))
            out = np.maximum(d * sgn, 0.0)
            pts.append(m)
            vec.append(-out[:, None] * surf.nrm[i])
        pts, vec = np.vstack(pts), np.vstack(vec)
        tree = cKDTree(pts)
        # smooth the pull over the skin so neighbouring parts move together
        nb = tree.query_ball_point(pts, 0.03)
        sm = np.array(
            [
                (vec[j] * np.exp(-((pts[j] - p) ** 2).sum(1) / (2 * 0.012**2))[:, None]).sum(0)
                / np.exp(-((pts[j] - p) ** 2).sum(1) / (2 * 0.012**2)).sum()
                for p, j in zip(pts, nb, strict=True)
            ]
        )
        self.corr = (tree, pts, sm, reach, sigma)
        self.surf = surf

    def inside(self, P, rad, margin=0.002, min_scale=0.6):
        """Keep each round-cone point's ball under MHR's skin: thin it first (to no less than
        min_scale of its radius), then push its centre in along the skin normal."""
        P, rad = P.copy(), np.array(rad, np.float64).copy()
        d, i = self.surf.tree.query(P)
        depth = -d * np.sign(np.einsum("ij,ij->i", P - self.surf.pts[i], self.surf.nrm[i]))
        rad = np.where(depth < rad + margin, np.maximum(rad * min_scale, depth - margin), rad)
        push = np.maximum(rad + margin - depth, 0.0)
        P -= push[:, None] * self.surf.nrm[i]
        return P, rad

    def thin_to_skin(self, path, radii, margin=0.002, floor=0.0015):
        """Cap a radius profile (even arc steps along path) so the ball at each step stays under the skin."""
        sp = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        u = np.linspace(0.0, sp[-1], len(radii))
        c = np.stack([np.interp(u, sp, path[:, k]) for k in range(3)], 1)
        d, i = self.surf.tree.query(c)
        depth = -d * np.sign(np.einsum("ij,ij->i", c - self.surf.pts[i], self.surf.nrm[i]))
        return np.minimum(radii, np.maximum(depth - margin, floor))

    def correct(self, x):
        if getattr(self, "corr", None) is None:
            return x
        tree, pts, sm, reach, sigma = self.corr
        x = np.atleast_2d(np.asarray(x, np.float64))
        out = x.copy()
        depth, _ = tree.query(x)
        for k, nb in enumerate(tree.query_ball_point(x, 2.5 * sigma)):
            if not nb or depth[k] > reach:
                continue
            w = np.exp(-((pts[nb] - x[k]) ** 2).sum(1) / (2 * sigma**2))
            c = (w[:, None] * sm[nb]).sum(0) / w.sum()
            out[k] = x[k] + c * (1.0 - depth[k] / reach)
        return out

    def map_rigid(self, p, a, b):
        seg = next(s for s in self.segs if s["a"] == a and s["b"] == b)
        return self.seg_map(seg, np.atleast_2d(p))[0]


ARM_KEYS = [
    "arm",
    "elbow",
    "cubital",
    "forearm",
    "wrist",
    "foveola",
    "palm",
    "hand",
    "bicipital",
    "nail plate.",
    "perionyx.",
]
LEG_KEYS = [
    "thigh",
    "knee",
    "popliteal",
    "of leg",
    "malleol",
    "ankle",
    "foot",
    "sole",
    "heel",
    "plantar",
    "hallucial",
    "metatarsal",
    "femoral",
    "(foot)",
]
HEAD_KEYS = [
    "frontal",
    "eyebrow",
    "mastoid",
    "occipital",
    "parietal",
    "temporal",
    "auric",
    "concha",
    "helix",
    "tragus",
    "lobule",
    "scapha",
    "fossa antihelica",
    "triangular fossa",
    "eminentia",
    "notch",
    "apex of",
    "crura",
    "intertragic",
    "orbital",
    "nasal",
    "mouth",
    "oral",
    "philtrum",
    "buccal",
    "mental",
    "parotid",
    "zygomatic",
    "nasolabial",
    "submandibular",
    "submental",
    "labial",
    "mentolabial",
]
NECK_KEYS = ["carotid", "muscular triangle", "sternocleidomastoid", "supraclavicular", "region of neck"]


def skin_classes(name):
    n = name.lower()
    s = side_of(name)
    cls = set()
    if any(k in n for k in ARM_KEYS) or "deltoid" in n:
        cls |= {f"arm_{s}"}
    if "deltoid" in n:
        cls |= {"torso"}
    if any(k in n for k in LEG_KEYS) or "gluteal" in n or "hip region" in n:
        cls |= {f"leg_{s}"}
    if "gluteal" in n or "hip region" in n:
        cls |= {"torso"}
    if any(k in n for k in HEAD_KEYS):
        cls |= {"head"}
    if any(k in n for k in NECK_KEYS):
        cls |= {"torso", "head"}
    return cls or {"torso"}


def mhr_surface_samples(n=300000, seed=0):
    f = MFACES
    tri = MPTS[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(f), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[pick]
    pts = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return pts, nrm


class MhrSurface:
    def __init__(self):
        self.pts, self.nrm = mhr_surface_samples()
        self.tree = cKDTree(self.pts)

    def signed(self, p):
        d, i = self.tree.query(p)
        sgn = np.sign(np.einsum("ij,ij->i", p - self.pts[i], self.nrm[i]))
        return d * sgn


def za_skin_by_class():
    out = {}
    for n in NAMES:
        if META[IDX[n]][0] == "skin":
            for c in skin_classes(n):
                out.setdefault(c, []).append(V(n))
    return {c: np.vstack(v) for c, v in out.items()}


def ring_offset(pts, a, b, t, R, rmax):
    d = b - a
    Ln = np.linalg.norm(d)
    dn = d / Ln
    c = a + t * d
    x = pts - c
    ax = x @ dn
    perp = x - ax[:, None] * dn
    sel = (np.abs(ax) < 0.012) & (np.linalg.norm(perp, axis=1) < rmax)
    if sel.sum() < 12:
        return None
    return perp[sel].mean(0)  # ring centroid relative to the axis


LIMB_SEGS = [
    ("{s}_uparm", "{s}_lowarm", "arm_{s}", 0.07),
    ("{s}_lowarm", "{s}_wrist", "arm_{s}", 0.06),
    ("{s}_upleg", "{s}_lowleg", "leg_{s}", 0.11),
    ("{s}_lowleg", "{s}_talocrural", "leg_{s}", 0.08),
]


def center_limbs(R):
    """Shift ZA limb landmarks so each limb axis sits in its skin the way MHR's does."""
    skin = za_skin_by_class()
    shifts = {}
    samples = mhr_surface_samples(200000)[0]
    for s, sx in (("l", 1), ("r", -1)):
        mpts = samples[samples[:, 0] * sx > 0.03]
        for a_, b_, cls, rmax in LIMB_SEGS:
            a, b = a_.format(s=s), b_.format(s=s)
            seg = next(g for g in R.segs if g["a"] == a and g["b"] == b)
            for t in (0.5, 0.75) if "up" in a else (0.3, 0.7):
                oz = ring_offset(skin[cls.format(s=s)], R.L[a], R.L[b], t, None, rmax)
                om = ring_offset(mpts, R.P[a], R.P[b], t, None, rmax * 1.15)
                if oz is None or om is None:
                    continue
                Rt = seg["slerp"](t).as_matrix()
                want = Rt.T @ om / R.s  # where the ring centroid should be, in ZA axes
                delta = oz - want  # move the ZA axis toward its ring by this much
                for j, w in ((a, 1 - t), (b, t)):
                    if "up" in j:
                        continue
                    shifts.setdefault(j, []).append((w, delta))
    for j, lst in shifts.items():
        w = np.array([x[0] for x in lst])
        dl = np.array([x[1] for x in lst])
        shifts[j] = (w[:, None] * dl).sum(0) / w.sum()
    return shifts


def mesh_graph(v, t):
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) + 1e-9
    n = len(v)
    return coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()


def mesh_volume(v, t):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _quantile_groups(x, k):
    order = np.argsort(x)
    return np.array_split(order, k)


def chain_volume(pts, rad):
    L = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return float((np.pi / 3 * L * (rad[:-1] ** 2 + rad[:-1] * rad[1:] + rad[1:] ** 2)).sum())


def _near(v, pts, frac=0.03, rad=0.006):
    """Indices of mesh vertices on or nearest to a set of points."""
    d, _ = cKDTree(pts).query(v)
    idx = np.where(d < rad)[0]
    if len(idx) < 3:
        idx = np.argsort(d)[: max(3, int(len(v) * frac))]
    return idx


def _sec_std(x, w, n2):
    """Spread across (sa) and thickness (sb) of a cross-section, with its bend removed."""
    xw, xn = x @ w, x @ n2
    sa = np.std(xw)
    if len(x) >= 8 and sa > 1e-5:
        A = np.stack([np.ones_like(xw), xw, xw * xw], 1)
        coef, *_ = np.linalg.lstsq(A, xn, rcond=None)
        sb = np.std(xn - A @ coef)
    else:
        sb = np.std(xn)
    return sa, max(sb, 1e-4)


def _end_groups(pieces, pts, w, k):
    """k end points for k side-by-side strands, from attachment pieces [(points, label)] or,
    without pieces, from an end region's points. Returns [(centre, {label: weight})]."""
    if not pieces:
        return [(pts[g].mean(0), {}) for g in _quantile_groups(pts @ w, k)]
    order = sorted(range(len(pieces)), key=lambda i: float(pieces[i][0].mean(0) @ w))
    if k <= len(pieces):
        out = []
        for grp in np.array_split(np.array(order), k):
            allp = np.vstack([pieces[i][0] for i in grp])
            lab = {}
            for i in grp:
                lab[pieces[i][1]] = lab.get(pieces[i][1], 0) + len(pieces[i][0])
            out.append((allp.mean(0), lab))
        return out
    allp = np.vstack([p for p, _ in pieces])
    labels = np.concatenate([[lab] * len(p) for p, lab in pieces])
    out = []
    for g in _quantile_groups(allp @ w, k):
        lab = {}
        for x in labels[g]:
            lab[x] = lab.get(x, 0) + 1
        out.append((allp[g].mean(0), lab))
    return out


def chains2(v, t, opieces=None, epieces=None, bins=7, kmin=1, kmax=8, flat=2.0):
    """Strands from origin to insertion through a mesh: [(points (bins+2, 3), radii (bins+2,),
    origin labels, insertion labels)].

    opieces/epieces: attachment areas [(points, label)] (None: the ends of the main axis).
    The mesh is cut into `bins` slices by geodesic distance from the two ends; a slice that is
    wide and flat is split side by side into k strands, and every attachment piece gets a strand."""
    opieces, epieces = opieces or [], epieces or []
    oset = np.vstack([p for p, _ in opieces]) if opieces else None
    eset = np.vstack([p for p, _ in epieces]) if epieces else None
    c, ax, sig = pca(v)
    if oset is None or eset is None:
        tt = (v - c) @ ax[0]
        lo, hi = v[tt < np.percentile(tt, 5)], v[tt > np.percentile(tt, 95)]
        known = oset if oset is not None else eset
        if known is not None:
            if np.linalg.norm(known.mean(0) - lo.mean(0)) > np.linalg.norm(known.mean(0) - hi.mean(0)):
                lo, hi = hi, lo  # lo: the end at the known attachment, hi: the free end
            if oset is None:
                oset = hi
            else:
                eset = hi
        else:
            oset, eset = lo, hi
    oc, ec = oset.mean(0), eset.mean(0)
    io, ie = _near(v, oset), _near(v, eset)
    G = mesh_graph(v, t)
    do = dijkstra(G, indices=io, min_only=True)
    de = dijkstra(G, indices=ie, min_only=True)
    oe = ec - oc
    tp = np.clip((v - oc) @ oe / max(oe @ oe, 1e-12), 0, 1)
    ok = np.isfinite(do) & np.isfinite(de) & (do + de > 0)
    if ok.mean() < 0.6:
        tg = tp
    else:
        tg = np.where(ok, do / np.where(ok, do + de, 1), tp)
    groups = [np.where((tg >= b / bins) & (tg <= (b + 1) / bins))[0] for b in range(bins)]
    cents = []
    for g in groups:
        cents.append(v[g].mean(0) if len(g) >= 4 else None)
    path = [oc] + [x for x in cents if x is not None] + [ec]
    path = np.array(path)
    secs = []
    aspects = []
    prev_w = None
    for b, g in enumerate(groups):
        if len(g) < 6:
            secs.append(None)
            continue
        q = v[g]
        cc = q.mean(0)
        # local tangent from neighbouring centroids
        lo = next((cents[i] for i in range(b - 1, -1, -1) if cents[i] is not None), oc)
        hi = next((cents[i] for i in range(b + 1, bins) if cents[i] is not None), ec)
        tan = hi - lo
        tan = tan / max(np.linalg.norm(tan), 1e-9)
        x = q - cc
        x = x - np.outer(x @ tan, tan)
        _, a2, s2 = pca(x + cc)
        w = a2[0] - tan * (a2[0] @ tan)
        w /= max(np.linalg.norm(w), 1e-9)
        if prev_w is not None and w @ prev_w < 0:
            w = -w
        prev_w = w
        n2 = np.cross(tan, w)
        sa, sb = _sec_std(x, w, n2)
        aspects.append(sa / max(sb, 1e-4))
        secs.append((g, cc, w, n2))
    k = int(np.clip(np.round(np.median(aspects) / flat) if aspects else 1, kmin, kmax))
    k = min(kmax, max(k, len(opieces), len(epieces)))
    sizes = [len(sec[0]) for sec in secs if sec is not None]
    k = max(1, min([k] + [x // 6 for x in sizes]), min(max(len(opieces), len(epieces)), kmax))
    strands = [[] for _ in range(k)]
    radii = [[] for _ in range(k)]
    first_w = last_w = None
    for sec in secs:
        if sec is None:
            continue
        g, cc, w, n2 = sec
        first_w = w if first_w is None else first_w
        last_w = w
        q = v[g]
        for i, sub in enumerate(_quantile_groups(q @ w, k)):
            p = q[sub]
            pc = p.mean(0)
            x = p - pc
            sa, sb = _sec_std(x, w, n2)
            strands[i].append(pc)
            radii[i].append(np.sqrt(2 * sa * sb))
    if first_w is None:
        return []
    o_parts = _end_groups(opieces, oset, first_w, k)
    e_parts = _end_groups(epieces, eset, last_w, k)
    out = []
    for i in range(k):
        if not strands[i]:
            continue
        pts = np.vstack([o_parts[i][0], *strands[i], e_parts[i][0]])
        r = np.array(radii[i])
        r = np.r_[0.5 * r[0], r, 0.5 * r[-1]]
        out.append((pts, np.maximum(r, 0.0008), o_parts[i][1], e_parts[i][1]))
    return out


SKIP_MUSCLE = (
    "fascia",
    "bursa",
    "septum",
    "retinacul",
    "sheath",
    "aponeurosis",
    "ligament",
    "tendinous arch",
    "iliopectineal arch",
    "iliotibial tract",
    "fascia lata",
    "calcaneal tendon",
    "linea alba",
    "common tendinous ring",
    "trochlea of superior oblique",
    "intermediate tendon",
    "superior tarsus",
    "inferior tarsus",
    "tendon of extensor digitorum longus",
)


# eye muscles move the eyeball, not a joint
EYE_MUSCLES = (
    "superior rectus",
    "inferior rectus",
    "lateral rectus",
    "medial rectus",
    "superior oblique muscle",
    "inferior oblique muscle",
    "levator palpebrae",
)


COMPLEX_BONES = {
    "vertebra": 4,
    "atlas": 3,
    "axis (c2)": 3,
    "sacrum": 5,
    "hip bone": 7,
    "scapula": 6,
    "frontal bone": 5,
    "parietal bone": 5,
    "occipital bone": 5,
    "temporal bone": 4,
    "sphenoid": 4,
    "mandible": 6,
    "maxilla": 3,
    "zygomatic": 2,
}


def bone_chains(name, v, t):
    """Round-cone chains for a bone: one chain through a long bone, several pieces for
    vertebrae, the pelvis, the scapula and the skull, whose shapes a single chain misses."""
    n = next((k for key, k in COMPLEX_BONES.items() if key in name.lower()), 0)
    if not n:
        return chains2(v, t, bins=5 if len(v) > 300 else 3)
    from scipy.cluster.vq import kmeans2

    _, lab = kmeans2(v, n, seed=0, minit="++")
    out = []
    for c in range(n):
        keep = lab == c
        if keep.sum() < 12:
            continue
        idx = np.full(len(v), -1)
        idx[keep] = np.arange(keep.sum())
        faces = idx[t]
        faces = faces[(faces >= 0).all(1)]
        sub = v[keep]
        if len(faces) >= 20:
            out += chains2(sub, faces, bins=3, kmax=3)
        else:
            cc, ax, sig = pca(sub)
            tt = (sub - cc) @ ax[0]
            pts = np.array([cc + ax[0] * tt.min() * 0.7, cc + ax[0] * tt.max() * 0.7])
            r = max(np.sqrt(2 * sig[1] * sig[2]), 0.001)
            out.append((pts, np.array([r, r]), {}, {}))
    return out


def base_of(name):
    return re.sub(r"\.[lr]$", "", name)


def attachments():
    """{base name: [(kind 'o'|'e', attachment mesh name, bone name)]}"""
    out = {}
    for r in META:
        if r[0] != "attachment":
            continue
        bone = str(r[2]).split("|")[0]
        if side_of(bone):
            cx = V(str(r[1])).mean(0)[0]
            if abs(cx) > 0.01:  # some attachments hang under the other side's bone
                bone = bone[:-1] + ("l" if cx > 0 else "r")
        m = re.match(r"^(.*)\.([oe])(\d*)([lr]?)$", str(r[1]))
        if not m:
            continue
        out.setdefault(m.group(1), []).append((m.group(2), str(r[1]), bone))
    return out


def muscle_names():
    return [n for n in NAMES if META[IDX[n]][0] == "muscle" and not any(k in n.lower() for k in SKIP_MUSCLE)]


ORD = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
}
HAND = {2: "index", 3: "middle", 4: "ring", 5: "pinky"}
SPINE = ["c_spine0", "c_spine1", "c_spine2", "c_spine3", "c_neck"]


def spine_joint_at(z, L):
    """The MHR spine joint whose segment holds height z (ZA space)."""
    zs = [L[j][2] for j in SPINE]
    for j, z1 in zip(SPINE, zs[1:], strict=False):
        if z < z1:
            return "root" if (j == "c_spine0" and z < L["c_spine0"][2]) else j
    return "c_spine3"


def bone_joint(name, L):
    """MHR joint that carries a Z-Anatomy bone (None = leave it out)."""
    n = name.lower()
    s = side_of(name) or "l"
    if any(k in n for k in ["sinus", "cells of ethmoid", "malleus", "incus", "stapes"]):
        return None
    if "mandible" in n or n.startswith("lower "):
        return "c_jaw"
    if any(
        k in n for k in ["hyoid", "thyroid cartilage", "cricoid", "arytenoid", "corniculate", "atlas", "axis (c2)"]
    ) or re.match(r"vertebra c\d", n):
        return "c_neck"
    if any(
        k in n
        for k in [
            "cranium",
            "frontal",
            "parietal",
            "occipital",
            "sphenoid",
            "ethmoid",
            "temporal",
            "nasal",
            "lacrimal",
            "vomer",
            "maxilla",
            "palatine",
            "zygomatic",
            "concha",
            "alar",
            "upper ",
        ]
    ):
        return "c_head"
    m = re.match(r"(costal cartilage of )?(\w+) rib", n)
    if m:
        v = f"Vertebra T{ORD[m.group(2)]}"
        return spine_joint_at(V(v).mean(0)[2], L)
    if n.startswith("vertebra") or "sternum" in n or "xiphoid" in n:
        return spine_joint_at(V(name).mean(0)[2], L)
    if any(k in n for k in ["sacrum", "coccyx", "hip bone"]):
        return "root"
    if "clavicle" in n or "scapula" in n:
        return f"{s}_clavicle"
    if "humerus" in n:
        return f"{s}_uparm"
    if "radius" in n or "ulna" in n:
        return f"{s}_lowarm"
    if any(
        k in n for k in ["scaphoid", "lunate", "triquetrum", "pisiform", "trapezium", "trapezoid", "capitate", "hamate"]
    ):
        return f"{s}_wrist"
    m = re.match(r"(\w+) metacarpal", n)
    if m:
        k = ORD[m.group(1)]
        return {1: f"{s}_thumb1", 5: f"{s}_pinky0"}.get(k, f"{s}_wrist")
    m = re.match(r"(proximal|middle|distal) phalanx of (\w+) finger of hand", n)
    if m:
        k = ORD[m.group(2)]
        if k == 1:
            return f"{s}_thumb2" if m.group(1) == "proximal" else f"{s}_thumb3"
        return f"{s}_{HAND[k]}" + {"proximal": "1", "middle": "2", "distal": "3"}[m.group(1)]
    if "femur" in n:
        return f"{s}_upleg"
    if any(k in n for k in ["patella", "tibia", "fibula"]):
        return f"{s}_lowleg"
    if "talus" in n:
        return f"{s}_talocrural"
    if "calcaneus" in n:
        return f"{s}_subtalar"
    if any(k in n for k in ["navicular", "cuboid", "cuneiform", "metatarsal", "sesamoid"]):
        return f"{s}_transversetarsal"
    if "phalanx" in n and "foot" in n:
        return f"{s}_ball"
    raise KeyError(name)


def bone_names():
    return [n for n in NAMES if META[IDX[n]][0] == "bone"]


# the bone segment of a joint used to place its bones rigidly
MAIN_CHILD = {
    "root": "c_spine0",
    "c_spine0": "c_spine1",
    "c_spine1": "c_spine2",
    "c_spine2": "c_spine3",
    "c_spine3": "c_neck",
    "c_neck": "c_head",
    "c_head": "c_head_null",
    "c_jaw": "c_jaw_null",
}


def main_segment(j):
    if j in MAIN_CHILD:
        return j, MAIN_CHILD[j]
    s, rest = j[:2], j[2:]
    table = {
        "clavicle": "uparm",
        "uparm": "lowarm",
        "lowarm": "wrist",
        "wrist": "middle1",
        "upleg": "lowleg",
        "lowleg": "talocrural",
        "talocrural": "transversetarsal",
        "subtalar": "transversetarsal",
        "transversetarsal": "ball",
        "ball": "toe_end",
        "pinky0": "pinky1",
        "thumb0": "thumb1",
        "thumb1": "thumb2",
        "thumb2": "thumb3",
        "thumb3": "thumb_null",
    }
    if rest in table:
        a = "talocrural" if rest == "subtalar" else rest
        return s + a, s + table[rest]
    m = re.match(r"(index|middle|ring|pinky)(\d)", rest)
    nxt = {"1": "2", "2": "3", "3": "_null"}[m.group(2)]
    return j, f"{s}{m.group(1)}{nxt}"


def snake(name):
    s = re.sub(r"[()]", "", name.lower())
    s = re.sub(r"\bmuscles?\b", "", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


ORGANS = {  # Z-Anatomy name -> (our name, kind, density, softness, home joint or None = by height)
    "Liver": ("liver", "liver", 1060, 0.4, None),
    "Stomach": ("stomach", "stomach", 1040, 0.6, None),
    "Duodenum": ("duodenum", "intestine", 1040, 0.6, None),
    "Pancreas": ("pancreas", "other", 1050, 0.5, None),
    "Gallbladder": ("gallbladder", "other", 1030, 0.6, None),
    "Spleen": ("spleen", "spleen", 1050, 0.5, None),
    "Transverse colon": ("transverse_colon", "intestine", 1040, 0.7, None),
    "Ascending colon": ("ascending_colon", "intestine", 1040, 0.7, None),
    "Descending colon": ("descending_colon", "intestine", 1040, 0.7, None),
    "Sigmoid colon": ("sigmoid_colon", "intestine", 1040, 0.7, None),
    "Greater omentum": ("greater_omentum", "intestine", 950, 0.8, None),
    "Urinary bladder": ("urinary_bladder", "bladder", 1020, 0.7, "root"),
    "Prostate": ("prostate", "other", 1050, 0.4, "root"),
    "Superior lobe of right lung": ("lung_superior_lobe.R", "lung", 300, 0.6, None),
    "Middle lobe of right lung": ("lung_middle_lobe.R", "lung", 300, 0.6, None),
    "Inferior lobe of right lung": ("lung_inferior_lobe.R", "lung", 300, 0.6, None),
    "Superior lobe of left lung": ("lung_superior_lobe.L", "lung", 300, 0.6, None),
    "Inferior lobe of left lung": ("lung_inferior_lobe.L", "lung", 300, 0.6, None),
    "Right atrium": ("heart_right_atrium", "heart", 1060, 0.3, None),
    "Left atrium": ("heart_left_atrium", "heart", 1060, 0.3, None),
    "Right ventricle": ("heart_right_ventricle", "heart", 1060, 0.3, None),
    "Left ventricle": ("heart_left_ventricle", "heart", 1060, 0.3, None),
    "Left lobe of thymus": ("thymus.L", "other", 1050, 0.5, None),
    "Right lobe of thymus": ("thymus.R", "other", 1050, 0.5, None),
    "Trachea": ("trachea", "other", 1100, 0.2, "c_neck"),
    "Thyroid gland": ("thyroid_gland", "other", 1050, 0.4, "c_neck"),
    "Laryngopharynx": ("laryngopharynx", "other", 1050, 0.4, "c_neck"),
    "Oropharynx": ("oropharynx", "other", 1050, 0.4, "c_neck"),
    "Tongue": ("tongue", "other", 1050, 0.5, "c_jaw"),
    "Submandibular gland.l": ("submandibular_gland.L", "other", 1050, 0.4, "c_jaw"),
    "Submandibular gland.r": ("submandibular_gland.R", "other", 1050, 0.4, "c_jaw"),
    "Sublingual gland.l": ("sublingual_gland.L", "other", 1050, 0.4, "c_jaw"),
    "Sublingual gland.r": ("sublingual_gland.R", "other", 1050, 0.4, "c_jaw"),
    "Parotid gland.l": ("parotid_gland.L", "other", 1050, 0.4, "c_head"),
    "Parotid gland.r": ("parotid_gland.R", "other", 1050, 0.4, "c_head"),
    "White matter of telencephalon.l": ("brain.L", "brain", 1040, 0.3, "c_head"),
    "White matter of telencephalon.r": ("brain.R", "brain", 1040, 0.3, "c_head"),
    "Sclera.l": ("eyeball.L", "other", 1010, 0.2, "c_head"),
    "Sclera.r": ("eyeball.R", "other", 1010, 0.2, "c_head"),
}


GROUP_MEMBERS = {
    "Quadriceps femoris muscle": ["rectus femoris", "vastus"],
    "Triceps surae muscle": ["soleus", "gastrocnemius"],
    "Biceps femoris muscle": ["biceps femoris"],
    "Biceps brachii muscle": ["biceps brachii"],
    "Triceps brachii muscle": ["triceps brachii"],
    "Deltoid muscle": ["deltoid"],
    "Pectoralis major muscle": ["pectoralis major"],
    "Iliopsoas muscle": ["psoas major", "iliacus"],
    "Erector spinae": ["iliocostalis", "longissimus", "spinalis"],
    "Levator ani": ["pubococcygeus", "iliococcygeus", "puborectalis", "pubo-analis"],
    "Masseter": ["masseter"],
    "Lateral pterygoid muscle": ["lateral pterygoid"],
    "Pronator teres": ["pronator teres"],
    "Flexor carpi ulnaris": ["flexor carpi ulnaris"],
    "Extensor carpi ulnaris": ["extensor carpi ulnaris"],
    "Flexor digitorum superficialis": ["flexor digitorum superficialis"],
    "Adductor pollicis": ["adductor pollicis"],
    "Tensor fasciae latae": ["tensor fasciae latae"],
    "Common flexor tendon": [
        "superficial head of pronator teres",
        "flexor carpi radialis",
        "palmaris longus",
        "humero-ulnar head of flexor digitorum",
        "humeral head of flexor carpi ulnaris",
    ],
    "Common extensor tendon": [
        "extensor carpi radialis brevis",
        "extensor digitorum.",
        "extensor digiti minimi",
        "humeral head of extensor carpi ulnaris",
    ],
}


def muscle_classes(name, attach_classes=()):
    """Body regions a muscle may reach: its Z-Anatomy group's region plus the regions of the
    bones it attaches to (a chest muscle reaches the arm only if it attaches to the arm)."""
    chain = " ".join(str(META[IDX[name]][2]).split("|")).lower()
    s = side_of(name)
    sides = [s] if s else ["l", "r"]
    if "upper limb" in chain:
        base = {f"arm_{x}" for x in sides}
    elif "lower limb" in chain:
        base = {f"leg_{x}" for x in sides}
    elif "cranial" in chain:
        base = {"head"}
    elif "cervical" in chain:
        base = {"head", "torso"}
    else:
        base = {"torso"}
    return base | set(attach_classes)


MISSING_ORIGIN = {"Rectus abdominis muscle": "Hip bone"}

SHARED_TENDON = [("lateral_head_of_gastrocnemius", "medial_head_of_gastrocnemius")]

HAND_JOINTS = ("wrist", "thumb", "index", "middle", "ring", "pinky")
FOOT_JOINTS = ("talocrural", "subtalar", "transversetarsal", "ball", "foot")


def finger_chain(j):
    """Joints from the hand (or foot) root to j: the joints a long tendon to j crosses."""
    m = re.match(r"([lr])_(thumb|index|middle|ring|pinky)(\d)$", j)
    if not m:
        return []
    s, f, k = m.group(1), m.group(2), int(m.group(3))
    first = 1
    return [f"{s}_{f}{i}" for i in range(first, k + 1)]


def tendon_route(name, rows, P):
    """Route long finger and toe tendons over the joints they cross: via points at each joint,
    on the palm or back side, riding on the bone before it, so flexors flex and extensors extend.
    rows: [(joint, world point)] origin, vias, insertion (left side). P: MHR joint positions."""
    (oj, po), *via, (ej, pe) = rows
    low = name.lower()
    dorsal = "extensor" in low or "abductor pollicis longus" in low
    s = ej[0]
    if oj[2:] in ("uparm", "lowarm") and finger_chain(ej):
        hand = P[f"{s}_middle1"] - P[f"{s}_wrist"]
        across = P[f"{s}_index1"] - P[f"{s}_pinky1"]
        n = np.cross(hand, across)
        n /= np.linalg.norm(n)
        sgn = -1.0 if dorsal else 1.0
        if dorsal and ej[-1] == "2" and "thumb" not in ej:
            ej = ej[:-1] + "3"  # the extensor hood carries on to the distal phalanx
        keep = [(j, p) for j, p in via if not j[2:].startswith(HAND_JOINTS)]
        new = [(f"{s}_lowarm", P[f"{s}_wrist"] + sgn * 0.010 * n)]
        chain = finger_chain(ej)
        parent = {c: (chain[i - 1] if i else f"{s}_wrist") for i, c in enumerate(chain)}
        for depth, c in enumerate(chain):
            new.append((parent[c], P[c] + sgn * (0.007 - 0.001 * depth) * n))
        # insert on the bone a little past its joint, on the same side
        nxt = ej[:-1] + str(int(ej[-1]) + 1) if ej[-1] in "12" else ej[:-1] + "_null"
        pe = P[ej] + 0.3 * (P[nxt] - P[ej]) + sgn * 0.004 * n
        return [(oj, po), *keep, *new, (ej, pe)]
    if oj[2:] in ("upleg", "lowleg") and ej[2:] == "ball":
        keep = [(j, p) for j, p in via if not j[2:].startswith(FOOT_JOINTS)]
        side_x = 1.0 if s == "l" else -1.0
        if dorsal:
            ankle = P[f"{s}_talocrural"] + np.array([0.0, -0.03, 0.0])
            ball = P[f"{s}_ball"] + np.array([0.0, 0.0, 0.012])
        else:
            ankle = P[f"{s}_talocrural"] + np.array([-0.015 * side_x, 0.025, -0.005])
            ball = P[f"{s}_ball"] + np.array([0.0, 0.0, -0.012])
        new = [(f"{s}_lowleg", ankle), (f"{s}_transversetarsal", ball)]
        return [(oj, po), *keep, *new, (ej, pe)]
    return rows


def radius_profile(P, rad, final, n=12, tendon=0.0025):
    """Radii at n even arc-length steps along the final path, from radii at the chain points P.
    Past the end of the belly (a routed tendon) the radius drops to a tendon's."""
    sp = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    sf = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(final, axis=0), axis=1))]
    u = np.linspace(0.0, sf[-1], n)
    r = np.interp(u, sp, rad)
    if sf[-1] > sp[-1] * 1.15:  # a long tendon was added past the belly
        past = u > sp[-2]
        r[past] = np.minimum(r[past], tendon)
    return r


def mirror_joint(j):
    return {"l_": "r_", "r_": "l_"}.get(j[:2], "") + j[2:] if j[:2] in ("l_", "r_") else j


def build(out):
    t0 = time.time()
    R = Retarget()
    R.build_correction()
    print("correction field", round(time.time() - t0, 1), "s")
    L = R.L
    INV = {j: np.linalg.inv(b) for j, b in MBIND.items()}
    FLIP = np.array([-1.0, 1.0, 1.0])

    def local(j, p):
        p = np.atleast_2d(p)
        return p @ INV[j][:3, :3].T + INV[j][:3, 3]

    def rnd(x, n=4):
        return np.round(np.asarray(x, float), n).tolist()

    def sides(world_rows, name):
        """The left (or midline) result and its mirror image on the right side."""
        yield name, world_rows, lambda j: j
        if name.endswith(".L"):
            yield name[:-2] + ".R", [(j, p * FLIP) for j, p in world_rows], mirror_joint

    # ---- bones (left and midline ones; the right side is their mirror image)
    bones_out = {}
    bone_pts, bone_lab, joint_of_bone = [], [], {}
    for b in bone_names():
        j = bone_joint(b, L)
        if j is None:
            continue
        joint_of_bone[b] = j
        v = V(b)
        bone_pts.append(v)
        bone_lab += [b] * len(v)
        if side_of(b) == "r":
            continue
        for pts, rad, _, _ in bone_chains(b, v, T(b)):
            # the same blended map as the muscles, so attachments stay on their bones
            P = R.correct(R.map(pts, joint_classes(j)))
            for jj, PP in ((j, P), (mirror_joint(j), P * FLIP)) if side_of(b) == "l" else ((j, P),):
                bones_out.setdefault(jj, []).append(
                    {"source": b, "points": rnd(local(jj, PP)), "radii": rnd(rad * R.s)}
                )
    bone_pts = np.vstack(bone_pts)
    bone_lab = np.array(bone_lab)
    bone_cls = {b: joint_classes(j) for b, j in joint_of_bone.items()}
    print("bones", sum(len(v) for v in bones_out.values()), "chains", round(time.time() - t0, 1), "s")

    trees = {}

    def nearest_bone(p, classes, dist=False):
        key = frozenset(classes)
        if key not in trees:
            arm_only = any(c.startswith("arm") for c in classes) and not any(c.startswith("leg") for c in classes)
            far = {"root", "c_spine0", "c_spine1"} if arm_only else set()
            m = np.array([bool(bone_cls.get(b, set()) & classes) and joint_of_bone.get(b) not in far for b in bone_lab])
            trees[key] = (cKDTree(bone_pts[m]), bone_lab[m])
        tree, lab = trees[key]
        d, i = tree.query(np.atleast_2d(p))
        return (lab[i], d) if dist else [lab[k] for k in i]

    # ---- muscles
    A = attachments()
    att_centres = [(str(r[2]).split("|")[0], V(str(r[1])).mean(0)) for r in META if r[0] == "attachment"]
    muscles, passive = [], []
    for n in muscle_names():
        side = side_of(n)
        if side == "r":
            continue
        v, t = V(n), T(n)
        base = base_of(n)
        chain = str(META[IDX[n]][2]).split("|")
        tiers = [list(A.get(base, [])), [], []]
        for g in chain:
            tiers[1] += A.get(base_of(g.removesuffix(".g")), [])
        low = n.lower()
        for g, keys in GROUP_MEMBERS.items():
            if g in A and any(k in low for k in keys):
                tiers[2] += A[g]
        mtree = cKDTree(v)
        found = {"o": [], "e": []}
        for level, tier in enumerate(tiers):
            got = {"o": [], "e": []}
            for kind, an, bone in tier:
                if found[kind]:
                    continue  # a better tier already gave this end
                av = V(an)
                cx = av.mean(0)[0]
                if side and np.sign(cx) != (1 if side == "l" else -1) and abs(cx) > 0.01:
                    continue
                d, _ = mtree.query(av)
                if level == 1 and not (d.min() < 0.008 or np.median(d) < 0.02):
                    continue
                if level == 2 and np.median(d) > 0.15:
                    continue
                got[kind].append((av, bone))
            for k in "oe":
                found[k] = found[k] or got[k]
        if base in MISSING_ORIGIN:
            # Z-Anatomy has no attachment mesh for this end: take the bone's surface under the muscle
            bone = MISSING_ORIGIN[base] + (f".{side}" if side else "")
            bv = V(bone)
            d, _ = mtree.query(bv)
            if (d < 0.015).sum() >= 3:
                found["o"] = [(bv[d < 0.015], bone)]
        att_cls = set()
        for _, bone in found["o"] + found["e"]:
            if bone in joint_of_bone:
                att_cls |= joint_classes(joint_of_bone[bone])
        allowed = muscle_classes(n, att_cls)
        strands = chains2(v, t, found["o"], found["e"])
        if not strands:
            print("no strands", n)
            continue

        def end_joint(labels, p, allowed=allowed):
            for b, _ in sorted(labels.items(), key=lambda x: -x[1]):
                if b in joint_of_bone:
                    return joint_of_bone[b]
            (b,), (d,) = nearest_bone(p, allowed, dist=True)
            if "torso" not in allowed and d > 0.02:
                # an unlabelled end far from its own region's bones (psoas on the lumbar spine)
                (bt,), (dt,) = nearest_bone(p, allowed | {"torso"}, dist=True)
                if dt < 0.5 * d:
                    b = bt
            return joint_of_bone.get(b)

        res = []
        for pts, rad, olab, elab in strands:
            limb = any(c.startswith(("arm", "leg")) for c in allowed)
            for which, lab in (("o", olab), ("e", elab)):
                if lab or not limb:
                    continue
                # a belly that ends in a separate tendon: follow it to the next attachment area ahead
                p = pts[0] if which == "o" else pts[-1]
                q = pts[1] if which == "o" else pts[-2]
                d = (p - q) / max(np.linalg.norm(p - q), 1e-9)
                here = joint_of_bone.get(nearest_bone(p, allowed)[0])
                best = None
                for bone, c in att_centres:
                    limbs = {c for c in allowed if c != "torso"}
                    if bone not in joint_of_bone or not (bone_cls[bone] & limbs) or joint_of_bone[bone] == here:
                        continue
                    w = c - p
                    dist = np.linalg.norm(w)
                    if dist < 0.004 or dist > 0.2 or (w @ d) / dist < 0.85:
                        continue
                    if best is None or dist < best[0]:
                        best = (dist, c, bone)
                if best is not None:
                    if which == "o":
                        pts, rad = np.vstack([best[1], pts]), np.r_[rad[0], rad]
                        olab = {best[2]: 1}
                    else:
                        pts, rad = np.vstack([pts, best[1]]), np.r_[rad, rad[-1]]
                        elab = {best[2]: 1}
            oj, ej = end_joint(olab, pts[0]), end_joint(elab, pts[-1])
            if any(k in low for k in EYE_MUSCLES):
                oj = ej = "c_head"
            res.append([pts, rad, oj, ej])
        active = [(r[2], r[3]) for r in res if r[2] != r[3]]
        if active:
            # strands of one muscle move the same joints
            oj0, ej0 = max(set(active), key=active.count)
            sib = [r for r in res if (r[2], r[3]) == (oj0, ej0)]
            for r in res:
                if r[2] != r[3]:
                    continue
                near = min(sib, key=lambda s: np.linalg.norm(s[0][-1] - r[0][-1]))
                if r[2] == oj0:
                    r[0], r[1] = np.vstack([r[0], near[0][-1]]), np.r_[r[1], r[1][-1]]
                else:
                    r[0], r[1] = np.vstack([near[0][0], r[0]]), np.r_[r[1][0], r[1]]
                r[2], r[3] = oj0, ej0
        nm = snake(base)
        sfx = {"l": ".L"}.get(side, "")
        for i, (pts, rad, oj, ej) in enumerate(res):
            vias = [joint_of_bone.get(b) for b in nearest_bone(pts[1:-1], allowed)]
            joints = {oj, ej, *vias} - {None}
            cls = set().union(*(joint_classes(j) for j in joints))
            P, rad_s = R.inside(R.correct(R.map(pts, cls)), rad * R.s)
            name = nm + (f"__s{i + 1}" if len(res) > 1 else "") + sfx
            r = rnd(rad_s)
            inner = list(range(1, len(pts) - 1))
            keep = inner[1::2] if len(inner) > 4 else inner
            rows = [(oj, P[0])] + [(vias[k - 1] or oj, P[k]) for k in keep] + [(ej, P[-1])]
            rows = tendon_route(n, rows, R.P)
            q = np.array([p for _, p in rows])
            _, near = cKDTree(P).query(q)
            q, _ = R.inside(q, np.minimum(rad_s[near], 0.004 if len(rows) > len(P) else 1.0))
            rows = [(j, p) for (j, _), p in zip(rows, q, strict=True)]
            rm = R.thin_to_skin(q, radius_profile(P, rad_s, q))
            rm = rnd(rm)
            for nm2, rows2, mj in sides(rows, name):
                if oj == ej:
                    jj = mj(oj)
                    all_pts = P * FLIP if nm2.endswith(".R") else P
                    passive.append(
                        {"name": nm2, "source": n, "joint": jj, "points": rnd(local(jj, all_pts)), "radii": r}
                    )
                    continue
                (o, po), *via, (e, pe) = rows2
                muscles.append(
                    {
                        "name": nm2,
                        "source": n,
                        "origin_joint": mj(o),
                        "insertion_joint": mj(e),
                        "origin_offset": rnd(local(mj(o), po)[0]),
                        "insertion_offset": rnd(local(mj(e), pe)[0]),
                        "via": [[mj(j), rnd(local(mj(j), pv)[0])] for j, pv in via],
                        "radii": rm,
                    }
                )
    # heads that share one tendon end where it ends (the calcaneal tendon)
    by_name = {m["name"]: m for m in muscles}
    for a, b in SHARED_TENDON:
        for sfx in (".L", ".R"):
            ma, mb = by_name.get(a + sfx), by_name.get(b + sfx)
            if ma and mb:
                ma["insertion_joint"], ma["insertion_offset"] = mb["insertion_joint"], mb["insertion_offset"]
    print("muscles", len(muscles), "passive", len(passive), round(time.time() - t0, 1), "s")

    # ---- organs
    organs = []
    for zn, (name, kind, dens, soft, home) in ORGANS.items():
        v, t = V(zn), T(zn)
        j = home or spine_joint_at(v.mean(0)[2], L)
        cls = joint_classes(j) | ({"torso"} if j == "root" else set())
        for i, (pts, rad, _, _) in enumerate(chains2(v, t, bins=5)):
            P = R.correct(R.map(pts, cls))
            organs.append(
                {
                    "name": name + (f"__s{i + 1}" if i else ""),
                    "source": zn,
                    "joint": j,
                    "kind": kind,
                    "density": dens,
                    "softness": soft,
                    "points": rnd(local(j, P)),
                    "radii": rnd(rad * R.s),
                }
            )
    print("organs", len(organs), round(time.time() - t0, 1), "s")
    data = {
        "about": "Bones, muscles, passive muscle tissue and organs of Z-Anatomy, retargeted onto Meta MHR's neutral "
        "body (mhr_neutral.json) and turned into round-cone chains by tools/zanatomy/build_body.py. Points are in "
        "each MHR joint's bind frame, metres. Strands of one muscle are named name__sN.",
        "license": "CC-BY-SA-4.0",
        "attribution": "Derived from Z-Anatomy (https://github.com/Z-Anatomy/Models-of-human-anatomy), CC BY-SA 4.0, "
        "itself based on BodyParts3D, (c) The Database Center for Life Science, CC BY-SA 2.1 JP. Changes: retargeted "
        "to MHR's skeleton and reduced to round-cone chains. The non-commercial Z-Anatomy parts (internal ear, kidney) "
        "are not used.",
        "scale": R.s,
        "bones": bones_out,
        "muscles": muscles,
        "passive": passive,
        "organs": organs,
    }
    with open(out, "w") as f:
        json.dump(data, f, separators=(",", ":"))


if __name__ == "__main__":
    load(sys.argv[1], sys.argv[2])
    build(sys.argv[3])
