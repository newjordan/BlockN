"""Finnish luhtiaitta: repeated log stores under one roof and an upper access gallery."""
from math import ceil
import sys

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('luhtiaitta', '1.0.0', 'Finnish Gallery Storehouse Architect')
PRODUCT = STYLE = 'finnish-luhtiaitta'
STAIRS = ('left-ascent', 'right-ascent')
VARIANTS = ('tarred-pine-and-split-shingle', 'red-ochre-and-grey-board')
KINDS = dict(pad='foundation', sill='beam', log='wall', gable='wall', door='door',
             joist='beam', board='floor', post='column', rail='beam', baluster='column',
             tread='stair', stringer='beam', rafter='beam', roof='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(pad='granite')
FORMS = {PRODUCT: form(PRODUCT, 'Side-by-side log stores with a shared covered gallery.',
                       (11, 6.6, 7), VARIANTS, KINDS, lines={'stair': STAIRS},
                       size=dict(width=(8, 18), height=(6, 8), depth=(6, 9)))}
random_controls = controls_for(sys.modules[__name__])
DOOR_W, DOOR_H = .92, 1.87
BASE = .26


class Luhtiaitta(Poem):
    module = sys.modules[__name__]
    SIZE = (6, 18)

    def layout(self):
        x = self.w/2-.36
        count = ceil(2*x/3.25)
        edges = [-x+2*x*i/count for i in range(count+1)]
        return edges, 2.54*self.vary('gallery-height', .025), self.line('stair') == STAIRS[1]

    def compose(self):
        red = self.variant == VARIANTS[1]
        wood = (116, 58, 43, 255) if red else (83, 61, 44, 255)
        self.PALETTE = dict.fromkeys(KINDS, wood) | dict(
            pad=(127, 123, 114, 255), roof=(107, 109, 103, 255) if red else (123, 100, 75, 255),
            board=(147, 126, 99, 255), door=(99, 82, 60, 255), tread=(135, 113, 87, 255))
        edges, deck, mirror = self.layout()
        x, b = edges[-1], self.d/2
        back, front, gallery = -b+.36, b-2.48, b-1.04
        ridge = (back+gallery)/2
        eave = deck+2.22
        for xx in edges:
            for zz in (back, front, gallery-.10):
                self.member('pad', xx-.18, xx+.18, 0, .18, zz-.19, zz+.19)
        for i, (l, r) in enumerate(zip(edges, edges[1:])):
            middle = (l+r)/2
            self.member('sill', l, r, .18, BASE, back-.09, back+.09, bay=i)
            self.member('sill', l, r, .18, BASE, front-.09, front+.09, bay=i)
            for level, (low, high) in enumerate(((BASE, deck-.11), (deck, eave-.08))):
                head = low+DOOR_H
                for y0, y1 in ((low, head), (head, high)):
                    count = ceil((y1-y0)/.24)
                    for k in range(count):
                        lo, hi = y0+(y1-y0)*k/count, y0+(y1-y0)*(k+1)/count
                        self.member('log', l, r, lo, hi, back-.09, back+.09, bay=i)
                        spans = ((l, middle-DOOR_W/2), (middle+DOOR_W/2, r)) if y0 == low else ((l, r),)
                        for c, d in spans:
                            self.member('log', c, d, lo, hi, front-.09, front+.09,
                                        bay=i, tier=level, facade=True)
                # Recessed individual plank doors; the log opening remains fixed.
                for j in range(5):
                    c = middle-DOOR_W/2+.012+j*.18
                    self.member('door', c, c+.175, low+.018, head-.018,
                                front-.072, front-.028, bay=i, tier=level)
                for y in (low+.28, head-.29):
                    self.member('door', middle-.49, middle+.49, y, y+.092,
                                front-.031, front+.007, bay=i, tier=level, ledge=True)
                self.member('sill', middle-.52, middle+.52, low-.07, low, front-.09, front+.22)
            n = ceil((r-l)/.54)
            for j in range(n+1):
                if i and not j:
                    continue
                xx = l+(r-l)*j/n
                self.member('joist', xx-.05, xx+.05, deck-.22, deck-.055, back, gallery)
        for xx in edges:
            for low, high in ((BASE, deck-.11), (deck, eave-.08)):
                n = ceil((high-low)/.24)
                for j in range(n):
                    self.member('log', xx-.09, xx+.09, low+(high-low)*j/n,
                                low+(high-low)*(j+1)/n, back+.09, front-.09, partition=True)
            self.member('post', xx-.072, xx+.072, .18, eave-.18, gallery-.18, gallery-.035)
        for l, r in zip(edges, edges[1:]):
            n = ceil((gallery-back+.09)/.24)
            for j in range(n):
                za, zb = (back-.09+(gallery-back+.09)*k/n for k in (j, j+1))
                self.member('board', l, r, deck-.055, deck, za, zb)
                if za < front:
                    self.member('board', l, r, .18, BASE, za, min(zb, front))
        for l, r in zip(edges, edges[1:]):
            self.member('rail', l, r, eave-.17, eave-.092, gallery-.145, gallery-.06)
            left = l+1.02 if l == -x and not mirror else l
            right = r-1.02 if r == x and mirror else r
            for y in (deck+.14, deck+.89):
                self.member('rail', left, right, y, y+.078, gallery-.145, gallery-.06, guard=True)

            count = ceil((right-left)/.15)
            for k in range(1, count):
                xx = left+(right-left)*k/count
                self.member('baluster', xx-.018, xx+.018, deck+.21, deck+.90,
                            gallery-.13, gallery-.075, guard=True)

        # A straight stair runs parallel to the facade and meets an unrailed landing.
        stair_top = (-x+1.02) * (-1 if mirror else 1)
        stair_foot = stair_top+(3.28 if not mirror else -3.28)
        za, zb = gallery+.04, b-.04
        n = ceil(deck/.185)
        for j in range(n):
            l, r = sorted(stair_foot+(stair_top-stair_foot)*k/n for k in (j, j+1))
            y = deck*(j+1)/n
            self.member('tread', l, r, y-.066, y, za, zb, step=j)
        for zz in (za+.10, zb-.10):
            self.mesh('stringer', hull([(xx, y-dy, zz+dz)
                                       for xx, y in ((stair_foot, deck/n), (stair_top, deck))
                                       for dy in (.066, .17) for dz in (-.044, .044)]))
        outside = x if mirror else -x
        l, r = sorted((outside, stair_top))
        self.member('board', l, r, deck-.13, deck, gallery, zb, landing=True)
        self.member('post', outside-.07, outside+.07, 0, deck+.95, zb-.14, zb)
        self.member('rail', l, r, deck+.89, deck+.97, zb-.09, zb)
        self.member('rail', outside-.045, outside+.045, deck+.89, deck+.97, gallery-.1, zb)

        # Covered gallery remains outside the storage partitions; the roof spans both.
        for end in (-1, 1):
            self.roof_plane('roof', [(-self.w/2, eave, end*b), (self.w/2, eave, end*b),
                                    (self.w/2, self.h, ridge), (-self.w/2, self.h, ridge)],
                            thickness=.063, course=.37, piece=.66 if red else .30,
                            rafter='rafter', spacing=.66, slope=end)
        for end in (-1, 1):
            xx = end*x
            for edge in (-b, b):
                def roof_at(z):
                    return self.h-(self.h-eave)*abs(z-ridge)/abs(edge-ridge)-.13

                a, c = sorted((ridge, edge + (.36 if edge < 0 else -1.04)))
                n = ceil((c-a)/.21)
                for j in range(n):
                    p, q = a+(c-a)*j/n, a+(c-a)*(j+1)/n
                    self.mesh('gable', hull([(u, y, v) for u in (xx-.065, xx+.065)
                                             for v in (p, q) for y in (eave-.08, roof_at(v))]))
        return self.document(dict(store_bays=len(edges)-1, gallery_height=deck,
                                  door_opening=[DOOR_W, DOOR_H]))


def build_document(request):
    return Luhtiaitta(request).compose()


def rule_checks(document, _form):
    building = Luhtiaitta(document.request)
    edges, deck, mirror = building.layout()
    x = edges[-1]
    l, r = (x-1.02, x) if mirror else (-x, -x+1.02)
    blockers = [p.id for p in document.placements if p.parameters.get('guard') and
                p.position[0]+p.dimensions[0]/2 > l+1e-7 and
                p.position[0]-p.dimensions[0]/2 < r-1e-7]
    yield ('landing_access', not blockers, 'The stair landing opens directly onto the gallery.',
           'Gallery guards obstruct the stair landing.', blockers)

    fronts = {}
    for p in document.placements:
        if p.parameters.get('facade'):
            fronts.setdefault((p.parameters['bay'], p.parameters['tier']), []).append(p)
    blocked = []
    complete = len(fronts) == 2*(len(edges)-1)
    for (bay, tier), pieces in fronts.items():
        mid = (edges[bay]+edges[bay+1])/2
        low = deck if tier else BASE
        blocked.extend(p.id for p in pieces
                       if abs(p.position[0]-mid)-p.dimensions[0]/2 < DOOR_W/2-1e-7
                       and p.position[1]-p.dimensions[1]/2 < low+DOOR_H-1e-7)
    yield ('independent_entries', complete and not blocked, 'Every store has its own framed entry.',
           'A store frontage is missing or its logwork crosses the doorway.', blocked)
