"""Lay out an elevation before cutting its stones. Distances are metres, Y up.

A bay is the *clear* interval between two shared supports, never a scaled
copy of a mesh. The proportions below are design choices, not span tables.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import acos, asin, hypot, sqrt
import random

from .masonry import MAX_LINTEL


@dataclass(frozen=True)
class Order:
    system: str
    head: str
    support: str
    cornice: str
    pitch: float
    pier_fraction: float
    # Field, dressings, accent. Keep colour and physical substance together.
    materials: tuple[tuple[str, str], ...]

    @property
    def rings(self):
        return {"lintel": 0, "horseshoe": 1}.get(self.head, 2)


ORDERS = {
    "egyptian": Order("Egyptian-inspired trabeated colonnade", "lintel", "bell", "cavetto", 2.8, .36,
                      (("sandstone", "d5ad79"), ("sandstone", "ebca8b"), ("glazed-tile", "23777b"))),
    "romanesque": Order("Romanesque round arcade", "round", "cushion", "corbels", 3., .30,
                        (("sandstone", "b38661"), ("limestone", "e9cda4"), ("sandstone", "895440"))),
    "andalusi": Order("Andalusi horseshoe arcade", "horseshoe", "turned", "alfiz", 2.85, .26,
                     (("limestone", "e9d8b7"), ("marble", "fff1d3"), ("fired-clay-brick", "b1452f"))),
    "gothic": Order("Gothic two-centred arcade", "pointed", "cluster", "gables", 3., .28,
                   (("limestone", "a8a092"), ("limestone", "ded6bb"), ("basalt", "544e4c"))),
    "victorian": Order("Victorian polychrome brick arcade", "segmental", "banded", "dentils", 3.3, .26,
                      (("fired-clay-brick", "ad523b"), ("limestone", "efc88c"), ("engineering-brick", "423e49"))),
}
RHYTHMS = ("auto", "uniform", "central", "alternating")


def traditions():
    return {f"baywork-{name}": {
        "name": order.system, "orders": [], "system": order.system,
        "rules": ["Fit whole bays to the frontage; mirror the clear spans",
                  f"Build {order.support} supports on individual bases up to a shared spring line",
                  ("Seat each unbroken lintel on two imposts" if order.head == "lintel" else
                   f"Close each {order.head} head with jointed voussoirs and a central key"),
                  f"Carry the {order.cornice} crown on continuous walling above the heads"],
        "load_path": [order.cornice, "spandrels", order.head, "imposts", order.support, "plinths"],
    } for name, order in ORDERS.items()}


@dataclass(frozen=True)
class Head:
    """Right half of a circular head relative to the centre of the spring line.

    An offset centre gives a two-centred point. Raising/lowering it gives a
    horseshoe/segment. The bed is cut horizontally, the crown vertically.
    """
    cx: float
    cy: float
    inner: float
    outer: float

    def angles(self, radius):
        return asin(-self.cy / radius), acos(-self.cx / radius)

    @property
    def rise(self):
        return self.cy + sqrt(self.outer**2 - self.cx**2)


def _head(shape, half, pier, curvature):
    if shape == "lintel":
        return None
    cx = -half * .62 * curvature if shape == "pointed" else 0.
    cy = half * {"horseshoe": .39, "segmental": -.80}.get(shape, 0.) * curvature
    inner = hypot(half - cx, cy)
    # Budget for the *widest* haunch, not just the foot of a horseshoe.
    reach = half + pier * .425
    outer = hypot(reach - cx, min(cy, 0.))
    return Head(cx, cy, inner, outer)


@dataclass(frozen=True)
class Bay:
    centre: float
    width: float
    sill: float
    head: Head | None


@dataclass(frozen=True)
class Layout:
    variant: str
    rhythm: str
    pier: float
    axes: tuple[float, ...]
    bays: tuple[Bay, ...]
    spring: float
    cornice: float
    bearing: float
    automatic: bool

    def describe(self):
        return {"tradition": f"baywork-{self.variant}", "rhythm": self.rhythm,
                "head": ORDERS[self.variant].head, "automatic_bays": self.automatic,
                "pier_width": self.pier, "pier_axes": list(self.axes),
                "spring": self.spring, "cornice_base": self.cornice,
                "bays": [{"centre": b.centre, "clear_width": b.width, "sill": b.sill,
                          "crown": self.spring + (b.head.rise if b.head else .4)} for b in self.bays]}


def layout(params, seed, automatic, clear=None):
    """Search up to 24 complete rhythms, or honour an explicit bay count exactly."""
    name, mode = params["variant"], params["openings"]
    order = ORDERS[name]
    width, height = params["width"], params["height"]
    if not .30 <= params["depth"] <= 1.5 or not 3.2 <= height <= 9.:
        raise ValueError("period bays require depth 0.30–1.50 m and height 3.2–9 m")
    if mode not in ("mixed", "window", "door", "arch"):
        raise ValueError("period bays require mixed, window, door or arch openings")
    variation = params.get("variation", 1.)
    if isinstance(variation, bool) or not isinstance(variation, (int, float)) or not 0 <= variation <= 1:
        raise ValueError("variation must be a number between 0 and 1")
    rhythm = params.get("rhythm", "auto")
    if rhythm not in RHYTHMS:
        raise ValueError(f"rhythm must be one of {', '.join(RHYTHMS)}")

    def draw(key):
        return random.Random(f"baywork:{name}:{seed}:{key}").uniform(-1., 1.) * variation

    if rhythm == "auto":
        r = draw("rhythm")
        rhythm = "central" if r > .28 else "alternating" if r < -.28 else "uniform"
    pitch = order.pitch * (1 + .08 * draw("pitch"))
    fraction = order.pier_fraction * (1 + .07 * draw("pier"))
    emphasis = (.10 if order.head == "lintel" else .22) * (1 + .30 * draw("emphasis"))
    curvature = 1 + .15 * draw("curvature")
    sill = min(1.12, .19 * height) * (1 + .10 * draw("sill")) if mode in ("mixed", "window") else 0.
    cornice = height - min(.85, .115 * height) * (1 + .08 * draw("crown"))
    minimum = max(1.05, clear.door_width if clear and mode != "window" else 0.)
    headroom = max(2.1, clear.door_height if clear and mode != "window" else 0.)
    candidates = sorted(range(1, 25), key=lambda n: abs(width / pitch - n)) if automatic else [params["bays"]]
    for count in candidates:
        pier = min(1.18, max(.50, width * fraction / (count + fraction)))
        bearing = min(.19, pier * .28)
        weights = []
        for i in range(count):
            central = abs(2 * i + 1 - count) <= 1
            alternate = min(i, count - 1 - i) % 2 == 0
            strong = (rhythm == "central" and central) or (rhythm == "alternating" and alternate)
            weights.append(1. + emphasis if strong else 1.)
        module = (width - (count + 1) * pier) / sum(weights)
        widest = max(weights) * module
        if min(weights) * module < minimum or widest > 3.4:
            continue
        if order.head == "lintel" and widest + 2 * bearing > MAX_LINTEL:
            continue
        axes, bays = [-width / 2 + pier / 2], []
        for i, weight in enumerate(weights):
            span = weight * module
            axes.append(axes[-1] + pier + span)
            window = mode == "window" or (mode == "mixed" and abs(2 * i + 1 - count) > 1)
            bays.append(Bay((axes[-1] + axes[-2]) / 2, span, sill if window else 0.,
                            _head(order.head, span / 2, pier, curvature)))
        rise = max(b.head.rise if b.head else .4 for b in bays)
        # Sacrifice plain frieze before sacrificing the usable opening.
        floor = max(headroom, max(b.sill for b in bays) + 1.05)
        spring = max(floor, cornice - rise - (.21 + .07 * draw("frieze")))
        if spring + rise + .10 <= cornice:
            return Layout(name, rhythm, pier, tuple(axes), tuple(bays), spring, cornice, bearing, automatic)
    raise ValueError(f"{name}: no complete bay layout fits {width:g} × {height:g} m with "
                     f"{minimum:g} m clearance and {headroom:g} m headroom; adjust width, height or bays")
