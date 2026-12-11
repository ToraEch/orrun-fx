# SPDX-License-Identifier: GPL-3.0-or-later
"""Plain English to an outfit spec.

    parse_outfit("a knee-length linen tunic with long sleeves, a leather belt with a brass buckle,
                  a pouch and a knife, and a wool cloak")

The parser is small and predictable on purpose: it knows garment, length,
sleeve, neckline, fit and material words, applies modifiers to the piece they
follow, and reports every word it did not use, so an agent (or a person) can
see what was left out and fill the spec in directly. An agent that reads a
picture writes the spec itself; the schema is in docs/CLOTH.md.
"""

from __future__ import annotations

import re

from .outfit import Item, Outfit, Piece, validate

# garment word -> (kind, defaults)
GARMENTS: dict[str, tuple[str, dict]] = {
    "shirt": ("top", {"length": "hip"}),
    "blouse": ("top", {"length": "hip", "material": "silk"}),
    "top": ("top", {"length": "hip"}),
    "tee": ("top", {"length": "hip", "sleeves": "short", "material": "cotton"}),
    "tshirt": ("top", {"length": "hip", "sleeves": "short", "material": "cotton"}),
    "tunic": ("top", {"length": "thigh"}),
    "smock": ("top", {"length": "thigh", "fit": "loose"}),
    "chemise": ("top", {"length": "knee"}),
    "jerkin": ("top", {"length": "hip", "sleeves": "none", "material": "leather"}),
    "vest": ("top", {"length": "hip", "sleeves": "none"}),
    "waistcoat": ("top", {"length": "hip", "sleeves": "none", "material": "wool"}),
    "jacket": ("top", {"length": "hip", "material": "canvas"}),
    "coat": ("top", {"length": "knee", "material": "wool"}),
    "dress": ("top", {"length": "knee"}),
    "gown": ("top", {"length": "ankle", "fit": "loose"}),
    "robe": ("top", {"length": "ankle", "fit": "loose"}),
    "kaftan": ("top", {"length": "ankle", "fit": "loose"}),
    "hoodie": ("top", {"length": "hip", "material": "cotton", "hood": True}),
    "parka": ("top", {"length": "thigh", "material": "canvas", "hood": True, "fit": "loose"}),
    "anorak": ("top", {"length": "hip", "material": "canvas", "hood": True}),
    "skirt": ("skirt", {"length": "knee"}),
    "trousers": ("pants", {}),
    "pants": ("pants", {}),
    "slacks": ("pants", {"material": "wool"}),
    "jeans": ("pants", {"material": "denim"}),
    "breeches": ("pants", {"length": "knee"}),
    "culottes": ("pants", {"length": "calf", "fit": "loose"}),
    "shorts": ("pants", {"length": "thigh"}),
    "leggings": ("pants", {"fit": "fitted", "material": "spandex"}),
    "kilt": ("skirt", {"length": "knee", "material": "wool", "fit": "fitted"}),
    "cape": ("cape", {"length": "hip"}),
    "mantle": ("cape", {"length": "hip"}),
    "cloak": ("cape", {"length": "knee"}),
    "belt": ("belt", {}),
    "girdle": ("belt", {}),
    "sash": ("belt", {"material": "silk", "buckle": None}),
}
ITEMS = {
    "pouch": "pouch", "purse": "pouch", "bag": "pouch", "satchel": "pouch",
    "knife": "sheath", "dagger": "sheath", "sheath": "sheath", "scabbard": "sheath", "tool": "sheath",
    "holster": "sheath", "wrench": "sheath", "hammer": "sheath",
    "canteen": "canteen", "flask": "canteen", "waterskin": "canteen", "bottle": "canteen",
}  # fmt: skip
SHEET_WORDS = {
    "cotton": "cotton", "linen": "linen", "wool": "wool", "woolen": "wool", "woollen": "wool", "felt": "wool",
    "silk": "silk", "satin": "silk", "silken": "silk", "denim": "denim", "leather": "leather", "canvas": "canvas",
    "nylon": "cryosuit_shell", "spandex": "spandex", "lycra": "spandex", "rubber": "rubber", "webbing": "nylon_webbing",
}  # fmt: skip
RIGID_WORDS = {
    "brass": "brass", "gold": "brass", "golden": "brass", "bronze": "brass", "steel": "steel", "iron": "steel",
    "silver": "steel", "metal": "steel", "aluminium": "aluminium", "aluminum": "aluminium", "tin": "aluminium",
    "titanium": "titanium", "plastic": "plastic", "wood": "wood", "wooden": "wood", "leather": "leather",
}  # fmt: skip
LENGTH_WORDS = {
    "cropped": "waist", "waist": "waist", "hip": "hip", "thigh": "thigh", "mini": "thigh", "knee": "knee",
    "midi": "calf", "calf": "calf", "tea": "calf", "ankle": "ankle", "floor": "ankle", "maxi": "ankle", "full": "ankle",
}  # fmt: skip
FIT_WORDS = {
    "fitted": "fitted", "tight": "fitted", "slim": "fitted", "pencil": "fitted", "straight": "fitted",
    "loose": "loose", "baggy": "loose", "flowing": "loose", "oversized": "loose", "flared": "loose", "full": "loose",
    "regular": "regular",
}  # fmt: skip
NECK_WORDS = {"v": "v", "vneck": "v", "round": "round", "crew": "round", "scoop": "round", "boat": "boat", "bateau": "boat", "wide": "boat"}
SIDE_WORDS = {"left": "left", "right": "right", "front": "front", "back": "back"}
UNSUPPORTED = {
    "hat", "boots", "shoes", "sandals", "gloves", "scarf", "armor", "armour", "necklace", "helmet", "mask", "socks",
    "apron", "harness", "backpack", "bandolier", "pockets", "pocket", "buttons", "zip", "zipper", "pleats", "pleated",
}  # fmt: skip
HOOD_WORDS = {"hood", "hooded", "cowl"}
COLLAR_WORDS = {"collar", "collared", "mandarin", "nehru", "band"}
RISE_WORDS = {"high": "high", "highwaisted": "high", "low": "low", "lowrise": "low", "hipster": "low", "mid": "mid"}
LOWER = ("skirt", "pants")
STOP = {
    "a", "an", "the", "and", "with", "plus", "of", "on", "in", "at", "to", "her", "his", "their", "its", "some", "length",
    "sleeve", "sleeves", "sleeved", "neck", "neckline", "necked", "buckle", "fit", "cut", "wearing", "wears", "worn",
    "over", "under", "hanging", "from", "by", "side", "made", "character", "outfit", "simple", "plain", "line",
    "is", "has", "who", "that", "dressed", "one", "pair", "style", "rise", "waisted", "up", "down",
}  # fmt: skip
LONG = {"top": "knee", "skirt": "ankle", "cape": "ankle", "pants": "ankle"}
SHORT = {"top": "waist", "skirt": "thigh", "cape": "hip", "pants": "thigh"}


def _words(text: str) -> list[str]:
    t = text.lower().replace("t-shirt", "tshirt").replace("v-neck", "vneck").replace("a-line", "flared")
    t = re.sub(r"high[- ]waist(ed)?", "highwaisted", t)
    t = re.sub(r"low[- ]rise", "lowrise", t)
    t = re.sub(r"[-/]", " ", t)
    return re.findall(r"[a-z]+", t)


def _clauses(text: str) -> list[list[str]]:
    parts = re.split(r",|;|\.|\band\b|\bwith\b|\bplus\b|\bover\b|\bunder\b", text.lower())
    return [w for w in (_words(p) for p in parts) if w]


def parse_outfit(text: str, name: str = "character") -> tuple[Outfit, dict]:
    """An ``Outfit`` from a sentence, and a report of what was used, assumed and ignored."""
    pieces: list[Piece] = []
    used: list[str] = []
    ignored: list[str] = []
    notes: list[str] = []

    def last(kind: str | None = None) -> Piece | None:
        for p in reversed(pieces):
            if kind is None or p.kind == kind:
                return p
        return None

    for words in _clauses(text):
        head = next((w for w in words if w in GARMENTS), None)
        item = next((w for w in words if w in ITEMS), None)
        sleeve_clause = any(w.startswith("sleeve") for w in words) or "sleeveless" in words
        neck_clause = any(w in ("neck", "neckline", "necked", "vneck") for w in words)
        buckle_clause = "buckle" in words
        piece: Piece | None = None
        if head:
            kind, defaults = GARMENTS[head]
            if any(p.kind == kind for p in pieces):
                notes.append(f"a second {kind} ({head}) was left out: one {kind} per outfit for now")
                ignored.append(head)
                continue
            if kind in LOWER and any(p.kind in LOWER for p in pieces):
                notes.append(f"{head} was left out: trousers and a skirt together are not supported yet")
                ignored.append(head)
                continue
            piece = Piece(kind=kind, **defaults)
            pieces.append(piece)
            used.append(head)
        elif item:
            belt = last("belt")
            if belt is None:
                belt = Piece(kind="belt")
                pieces.append(belt)
                notes.append(f"added a leather belt to carry the {item}")
            side = next((SIDE_WORDS[w] for w in words if w in SIDE_WORDS), "auto")
            mat = next((RIGID_WORDS[w] for w in words if w in RIGID_WORDS), None)
            belt.items.append(Item(ITEMS[item], material=mat, side=side))
            used.append(item)
            used += [w for w in words if w in SIDE_WORDS or w in RIGID_WORDS]
            ignored += [w for w in words if w not in ITEMS and w not in SIDE_WORDS and w not in RIGID_WORDS and w not in STOP]
            continue
        elif sleeve_clause or neck_clause:
            piece = last("top")
        elif buckle_clause:
            piece = last("belt")
        else:
            piece = last()
        if piece is None:
            ignored += [w for w in words if w not in STOP]
            continue
        for i, w in enumerate(words):
            nxt = words[i + 1] if i + 1 < len(words) else ""
            if w == head:
                continue
            if w in UNSUPPORTED:
                ignored.append(w)
                notes.append(f"{w}: not supported yet")
            elif w in HOOD_WORDS:
                if piece.kind == "top" and piece.collar == "none":
                    piece.hood = True
                    used.append(w)
                else:
                    ignored.append(w)
                    notes.append(f"{w}: hoods go on tops for now (not on a {piece.kind}, nor with a collar)")
            elif w in COLLAR_WORDS or (w == "stand" and nxt == "collar"):
                if piece.kind == "top" and not piece.hood:
                    piece.collar = "stand"
                    used.append(w)
                else:
                    ignored.append(w)
                    notes.append(f"{w}: collars go on tops for now (not on a {piece.kind}, nor with a hood)")
            elif w in RISE_WORDS and piece.kind in LOWER and (w not in ("high", "low", "mid") or nxt in ("rise", "waisted", "waist")):
                piece.rise = RISE_WORDS[w]
                used.append(w)
            elif sleeve_clause and w in FIT_WORDS and piece.kind == "top":
                piece.sleeve_fit = FIT_WORDS[w]
                used.append(w)
            elif w == "sleeveless" or (w == "no" and nxt.startswith("sleeve")):
                piece.sleeves = "none"
                used.append(w)
            elif sleeve_clause and w in ("long", "short", "elbow", "three", "quarter"):
                piece.sleeves = {"long": "long", "short": "short"}.get(w, "elbow")
                used.append(w)
            elif w in NECK_WORDS and (neck_clause or w == "vneck"):
                piece.neckline = NECK_WORDS[w]
                used.append(w)
            elif buckle_clause and piece.kind == "belt" and w in RIGID_WORDS:
                piece.buckle = RIGID_WORDS[w]
                used.append(w)
            elif w in ("buckleless", "unbuckled") or (w == "no" and nxt == "buckle"):
                piece.buckle = None
                used.append(w)
            elif w in SHEET_WORDS and not buckle_clause:
                piece.material = SHEET_WORDS[w]
                used.append(w)
            elif w in LENGTH_WORDS and piece.kind != "belt" and not (w == "full" and nxt != "length"):
                piece.length = LENGTH_WORDS[w]
                used.append(w)
            elif w in ("long", "short") and piece.kind in LONG:
                dress_like = head in ("dress", "gown", "robe", "kaftan", "chemise", "coat")
                piece.length = "ankle" if (w == "long" and dress_like) else (LONG if w == "long" else SHORT)[piece.kind]
                used.append(w)
            elif w in FIT_WORDS:
                piece.fit = FIT_WORDS[w]
                used.append(w)
            elif w not in STOP and w not in ("no",):
                ignored.append(w)
    if not pieces:
        raise ValueError("no garment found in the description; try words like tunic, dress, skirt, cloak or belt")
    out = Outfit(name=name, pieces=pieces)
    validate(out)
    return out, {"used": used, "ignored": sorted(set(ignored)), "notes": notes}
