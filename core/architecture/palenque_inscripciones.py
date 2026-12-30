"""Palenque · a Classic Maya temple mountain cut open by a funerary stair.

An interpretation, not a measured reconstruction. Metres, Y up, stairs face -Z.
The nine terrace lifts stop at a common rectangular well. Inside it the two
flights are built tread by tread, with fill *below* the tread and *above* the
lintel, never across the passage. The bend, tomb and both transverse galleries
use the same corbel section, turned through a quarter circle at the summit.
"""
from math import ceil
import sys

from .compiler import compile_document
from .historic import Composer, Form, box_mesh
from .schema import ArchitectInfo, BuildRequest

PRODUCT = "palenque-inscripciones"
ARCHITECT = ArchitectInfo(PRODUCT, "1.0.0", "Palenque · House of the Inscriptions")
FORMS = {PRODUCT: Form(PRODUCT, ARCHITECT.title, (65, 29, 66), ("funerary",),
                       frozenset({"batter", "ascent", "descent", "corbel", "closure", "comb"}))}
KINDS = {
    "lift": "core", "pavement": "slab", "batter": "wall", "lip": "wall",
    "apron": "wall", "ascent": "circulation", "cheek": "slab", "descent": "circulation",
    "jamb": "wall", "lintel": "entablature", "corbel": "vault", "haunch": "vault",
    "closure": "vault", "cornice": "entablature", "comb": "wall", "tablet": "ornament",
    "ochre": "ornament", "jade": "ornament", "shell": "ornament", "bier": "slab",
}
SUBSTANCES = dict.fromkeys(("tablet", "ochre", "shell", "jade", "apron"), "lime-plaster")
DEFAULT_SUBSTANCE = "limestone"
BASE, TOP = .5, 18.5
FOOT = -32.8
# Across-axis, centre, longitudinal limits and floor of each vault.
VAULTS = {
    "turn": (0, 0, -8.7, -6.3, 9.5),
    "crypt": (0, 1.5, 5.5, 13.5, BASE),
    "portico": (2, -2.6, -11, 11, TOP),
    "sanctum": (2, 3.4, -11, 11, TOP),
}


def joints(a, b, pitch, stagger=False):
    """Equal stretchers or two half closers and a shifted bond."""
    n = ceil((b - a) / pitch - 1e-8)
    if n > 0:
        cuts = [a] + [a + (b - a) * (i - .5 * stagger) / n for i in range(1, n + stagger)] + [b]
        yield from zip(cuts, cuts[1:])


class Temple(Composer):
    module = sys.modules[__name__]
    PALETTE = {
        "lift": (159, 132, 98, 255), "batter": (198, 162, 117, 255),
        "lip": (244, 209, 153, 255), "apron": (170, 61, 39, 255),
        "cheek": (186, 72, 39, 255), "corbel": (226, 195, 153, 255),
        "closure": (232, 162, 75, 255), "cornice": (244, 205, 136, 255),
        "comb": (186, 90, 56, 255), "tablet": (154, 51, 37, 255),
        "ochre": (242, 158, 62, 255), "shell": (255, 232, 180, 255),
        "jade": (42, 153, 143, 255), "bier": (167, 67, 47, 255),
    }

    def mass(self, x0, x1, y0, y1, z0, z1, role="lift"):
        core = role == "lift"
        for a, b in joints(x0, x1, 4.1 if core else 2.35):
            for c, d in joints(z0, z1, 4.1 if core else 2.35):
                for low, high in joints(y0, y1, 1.6 if core else .7):
                    self.member(role, a, b, low, high, c, d, unit="core" if core else "flag")

    def cut(self, role, x0, x1, y0, y1, z0, z1, dx=0, dz=0, **tags):
        """Only the outer arris leans; the joint against the core stays plumb."""
        mesh = box_mesh(((x0+x1)/2, (y0+y1)/2, (z0+z1)/2), (x1-x0, y1-y0, z1-z0))
        v = mesh.vertices.copy()
        top = v[:, 1] > y0 + 1e-6
        for axis, delta, mid in ((0, dx, (x0+x1)/2), (2, dz, (z0+z1)/2)):
            v[top & ((v[:, axis] - mid) * delta < 0), axis] += delta
        if role == "cheek":
            v[top & (v[:, 2] > (z0+z1)/2), 1] += .25
        mesh.vertices = v
        self.mesh(role, mesh, **tags)

    def terrace(self, tier):
        y = BASE + 2 * tier
        w = 32 - 2 * tier
        front, back = FOOT + 2.4 * (tier + 1), 32 - 2 * tier
        u, a, b = w - 1.2, front + 1.2, back - 1.2
        # Four fields around the stair well. Each has its own level walking surface.
        for x0, x1, z0, z1 in ((-u, -5, a, b), (5, u, a, b),
                               (-5, 5, a, -9.7), (-5, 5, 14.5, b)):
            self.mass(x0, x1, y, y+1.6, z0, z1)
            self.mass(x0, x1, y+1.6, y+2, z0, z1, "pavement")
        for j in range(5):
            sloped = j < 3
            setback = j * .18 if sloped else (.36 if j == 3 else .16)
            low = y + min(j, 3) * .5 + max(0, j-3) * .25
            high = low + (.5 if sloped else .25)
            role = "batter" if sloped else ("apron" if j == 3 else "lip")

            def stone(x0, x1, z0, z1, sx, sz):
                if sloped:
                    self.cut(role, x0, x1, low, high, z0, z1, -.18*sx, -.18*sz, tier=tier)
                else:
                    self.member(role, x0, x1, low, high, z0, z1, tier=tier)

            for s in (-1, 1):
                left, right = sorted((s*u, s*(w-setback)))
                for c, d in joints(a, b, 1.5, j % 2):
                    stone(left, right, c, d, s, 0)
                for z0, z1, sign in ((front+setback, a, -1), (b, back-setback, 1)):
                    stone(left, right, z0, z1, s, sign)
                    for c, d in joints(4.8 if sign < 0 else 0, u, 1.5, j % 2):
                        stone(*sorted((s*c, s*d)), z0, z1, 0, sign)
        # The stair replaces the central strip of facing, not a second skin over it.
        self.mass(-4.8, 4.8, y, y+1.6, front, a)
        self.mass(-4.8, 4.8, y+1.6, y+2, front, a, "pavement")
        for j in range(8):
            z = front - 2.4 + .3*j
            low = y + .25*j
            self.mass(-4.8, 4.8, y, low, z, z+.3)
            for k in range(-4, 4):
                self.member("ascent", 1.2*k, 1.2*(k+1), low, low+.25, z, z+.3,
                            tread=8*tier+j, lane=k)
            for s in (-1, 1):
                self.cut("cheek", *sorted((s*3.6, s*4.8)), low+.25, low+.5, z, z+.3)

    def vault(self, name):
        """Paired projecting headers with packed tails; one closing flag per bay."""
        axis, center, start, end, floor = VAULTS[name]
        spring = floor + 3
        for bay, (a, b) in enumerate(joints(start, end, 1.25)):
            def piece(role, left, right, y, **tags):
                span = center+left, center+right
                x, z = (span, (a, b)) if axis == 0 else ((a, b), span)
                self.member(role, *x, y, y+.35, *z, vault=name, bay=bay, **tags)

            for side in (-1, 1):
                for course in range(8):
                    y = spring + .35*course
                    nose = 2.4 - .25*(course+1)
                    tail = min(3, nose+1.35)
                    piece("corbel", *sorted((side*nose, side*tail)), y, side=side, course=course)
                    if tail < 3-1e-6:
                        piece("haunch", *sorted((side*tail, side*3)), y)
                for c, d in joints(.8, 3, 1.25):
                    piece("haunch", *sorted((side*c, side*d)), spring+2.8)
            piece("closure", -.8, .8, spring+2.8)
        return spring + 3.15

    def chamber(self, name):
        _, x, a, b, floor = VAULTS[name]
        self.mass(-5, 5, BASE, floor-.4, a, b)
        if floor > BASE:
            self.mass(-5, 5, floor-.4, floor, a, b, "pavement")
        for left, right in ((-5, x-3), (x+3, 5)):
            self.mass(left, right, floor, TOP, a, b)
        for s in (-1, 1):
            for j in range(6):
                for z0, z1 in joints(a, b, 1.3, j % 2):
                    self.member("jamb", *sorted((x+s*2.4, x+s*3)), floor+j*.5,
                                floor+(j+1)*.5, z0, z1)
        self.mass(x-3, x+3, self.vault(name), TOP, a, b)

    def passage(self):
        self.mass(-5, 5, BASE, TOP, -9.7, -8.7)
        self.chamber("turn")
        self.chamber("crypt")
        self.mass(-5, 5, BASE, TOP, 13.5, 14.5)
        for a, b in ((-5, -2.7), (-.3, .3), (2.7, 5)):
            self.mass(a, b, BASE, TOP, -6.3, 4.5)
        for flight, x in enumerate((-1.5, 1.5)):
            for i in range(36):
                z = 4.2 - .3*i if not flight else -6.3 + .3*i
                h = TOP - 9*flight - .25*(i+1)
                self.mass(x-1.2, x+1.2, BASE, h-.25, z, z+.3)
                if h > BASE:
                    self.member("descent", x-1.2, x+1.2, h-.25, h, z, z+.3, flight=flight, tread=i)
                for side in (-1, 1):
                    self.mass(*sorted((x+side*.9, x+side*1.2)), h, min(TOP, h+2.5), z, z+.3)
                if h+3 <= TOP:
                    self.member("lintel", x-1.2, x+1.2, h+2.5, h+3, z, z+.3, unit="lintel")
                    self.mass(x-1.2, x+1.2, h+3, TOP, z, z+.3)
                elif h+2.5 < TOP:
                    for side in (-1, 1):
                        self.mass(*sorted((x+side*.9, x+side*1.2)), h+2.5, TOP, z, z+.3)
        # At the far end of the bottom flight the tomb door is under the arrival landing.
        for a, b in ((-5, .6), (2.4, 5)):
            self.mass(a, b, BASE, 3, 4.5, 5.5)
        self.mass(-5, .3, 3, 3.5, 4.5, 5.5)
        self.member("lintel", .3, 2.7, 3, 3.5, 4.5, 5.5, unit="lintel")
        self.mass(2.7, 5, 3, 3.5, 4.5, 5.5)
        self.mass(-5, 5, 3.5, TOP, 4.5, 5.5)
        # A stepped funerary couch and inlaid lid leave a circuit on all sides.
        for low, high, radius, length, role in ((.5,.8,1,2.1,"bier"), (.8,1.45,.84,1.85,"pavement"),
                                                (1.45,1.7,1,2,"bier"), (1.7,1.8,.85,1.9,"ochre")):
            self.mass(1.5-radius, 1.5+radius, low, high, 9.5-length, 9.5+length, role)
        for j, half in enumerate((.2,.4,.6,.2,.7,.2,.4,.2,.2)):
            self.member("jade", 1.5-half, 1.5+half, 1.8, 1.85, 7.8+j*.38, 8.14+j*.38)

    def screen(self, z, doors):
        for j in range(6):
            y = TOP + .5*j
            radius = 1.2 if j == 5 else .9
            left = -11
            for x in (*doors, 11+radius):
                for a, b in joints(left, x-radius, 1.4, j % 2):
                    self.member("jamb", a, b, y, y+.5, z, z+1.2)
                if j == 5 and x < 11:
                    self.member("lintel", x-radius, x+radius, y, y+.5, z, z+1.2, unit="lintel")
                left = x+radius

    def mask(self, x, y, z):
        """Stepped stucco brows, shell eyes, ear flares and a jade mouth bar."""
        self.add("tablet", (x,y,z-.07), (1.64,2.38,.14))
        for s in (-1, 1):
            for dx, dy, w, h, color in ((.32,.78,.64,.2,"ochre"), (.53,.54,.54,.2,"shell"),
                                        (.34,.17,.29,.32,"shell"), (.64,-.25,.24,.52,"jade"),
                                        (.42,-.75,.22,.28,"ochre"), (.13,-.92,.22,.25,"shell")):
                self.add(color, (x+s*dx, y+dy, z-.24), (w,h,.2))
        self.add("ochre", (x,y+.05,z-.31), (.32, .75, .34))
        self.add("jade", (x,y-.48,z-.24), (.94,.18,.2))

    def sanctuary(self):
        self.screen(-6.2, (-9, -4.5, 0, 4.5, 9))
        self.screen(-.2, (-7, 0, 7))
        self.screen(5.8, ())
        for name in ("portico", "sanctum"):
            roof = self.vault(name)
        for s in (-1, 1):
            # T-shaped lights are voids cut through the full thickness of the end walls.
            for j in range(6):
                y = TOP + .5*j
                half = {2: .22, 3: .22, 4: .62}.get(j, 0)
                for center, start, end in ((-2.6, -6.2, .4), (3.4, .4, 7)):
                    if j == 5:
                        half = 1
                        self.member("lintel", *sorted((s*11, s*12.2)), y, y+.5,
                                    center-half, center+half, unit="lintel")
                    for a, b in ((start, center-half), (center+half, end)):
                        for c, d in joints(a, b, 1.4, j % 2):
                            self.member("jamb", *sorted((s*11, s*12.2)), y, y+.5, c, d)
            self.mass(*sorted((s*11, s*12.2)), TOP+3, roof, -5.6, 6.4, "pavement")
            for j in range(9):
                y = TOP + 3 + j*.35
                edge = 6 + (1 if j in (0, 8) else .8 - .075*j)
                for a, b in joints(-12.2, 12.2, 1.4, j % 2):
                    self.member("cornice" if j in (0, 8) else "apron", a, b, y, y+.35,
                                *sorted((.4+s*6, .4+s*edge)))
            for x in (11, 6.75, 2.25):
                self.mask(s*x, TOP+1.4, -6.2)
            for x in (3.8, 8.5):
                self.mask(s*x, TOP+1.4, 5.8)  # face into the rear gallery
        self.mass(-12.2, 12.2, roof, roof+.35, -6.6, 7.4, "cornice")
        # Openwork crest bears over the spine, not over the thin vault closures.
        for level, count in enumerate((8, 6, 4)):
            y = roof + .35 + 1.35*level
            for i in range(-count, count+1):
                x = 1.25*i
                for j in range(2):
                    self.member("comb", x-.33, x+.33, y+.5*j, y+.5*(j+1), -.2, 1)
                self.member("cornice", x-.625, x+.625, y+1, y+1.35, -.32, 1.12)
                self.add("jade" if i % 2 else "ochre", (x, y+.5, -.325), (.43,.55,.25))

    def compose(self):
        self.mass(-32.5, 32.5, 0, BASE, FOOT-.7, 32.5, "pavement")
        for tier in range(9):
            self.terrace(tier)
        self.passage()
        self.sanctuary()
        return self.document({"terraces": 9, "vaults": list(VAULTS), "steps": [72, 36, 36]})


def route():
    """(x, z, walking level): ascent, galleries, reverse flights and tomb circuit."""
    for x in (-3, -1.8, -.6, .6, 1.8, 3):
        yield x, FOOT-.35, BASE
        for i in range(72):
            yield x, FOOT+.3*(i+.5), BASE+.25*(i+1)
    for i in range(55):
        yield .35, -11.1+.3*i, TOP
    for z in (-2.6, 5.1):
        for i in range(41):
            yield i*.5-10, z, TOP
    for delta in (-.6, 0, .6):
        for i in range(36):
            yield -1.5+delta, 4.35-.3*i, TOP-.25*(i+1)
            yield 1.5+delta, -6.15+.3*i, 9.5-.25*(i+1)
        for i in range(11):
            yield -1.5+.3*i, -7.5+delta, 9.5
        for i in range(9):
            yield 1.5+delta, 4.65+.3*i, BASE
    for i in range(21):
        yield 0, 6.5+.3*i, BASE
        yield 3, 6.5+.3*i, BASE
    for i in range(11):
        yield .3*i, 6.5, BASE
        yield .3*i, 12.5, BASE


def build():
    request = BuildRequest(architect=PRODUCT, product=PRODUCT, style="maya", detail="concept")
    return compile_document(Temple(request).compose())
