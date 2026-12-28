"""Telemark loft: stacked log rooms with an independent upper gallery and stair."""
from math import ceil
import sys

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('telemarkloft', '1.0.0', 'Telemark Loft Architect')
PRODUCT = STYLE = 'telemark-gallery-loft'
SIZE = dict(width=(8, 13), height=(6, 9), depth=(5, 8))
VARIANTS = ('tarred-pine-and-slate', 'silver-pine-and-split-shingle')
PROFILES = ('left-stair', 'right-stair')
KINDS = dict(pier='foundation', sill='beam', log='wall', gable='wall',
             joist='beam', deck='floor', post='column', rail='beam', baluster='column',
             tread='stair', stringer='beam', rafter='beam', cover='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(pier='granite', cover='slate')
FORMS = {PRODUCT: form(PRODUCT, 'A two-storey Telemark log loft with an external gallery stair.',
                       (9, 7, 6), VARIANTS, KINDS, size=SIZE, lines={'stair': PROFILES})}
DOOR = 1.02


class Loft(Poem):
    module = sys.modules[__name__]
    SIZE = (5, 13)

    def layout(self):
        floor = 2.65*self.vary('upper-floor', .04)
        eave = floor + 2.48
        stair = -1 if self.line('stair') == PROFILES[0] else 1
        return floor, eave, stair

    def substance(self, role, kind):
        return 'softwood' if role == 'cover' and self.variant == VARIANTS[1] else super().substance(role, kind)

    def compose(self):
        floor, eave, stair = self.layout()
        silver = self.variant == VARIANTS[1]
        timber = (139, 125, 107) if silver else (102, 68, 42)
        self.PALETTE = dict.fromkeys(KINDS, timber+(255,)) | dict(
            pier=(119, 120, 115, 255), rail=(91, 53, 34, 255),
            cover=(130, 103, 76, 255) if silver else (57, 65, 73, 255))
        x, z = self.w/2, self.d/2
        a, back, front = x-.48, -z+.34, z-1.82
        lower = a-.38
        deck = z-.66
        ridge = (back+deck)/2
        door_x = -stair*lower*.53
        spans = ceil(2*lower/2.1)
        for i in range(spans+1):
            xx = -lower+2*lower*i/spans
            for zz in (back+.23, front-.23):
                self.member('pier', xx-.22, xx+.22, 0, .38, zz-.22, zz+.22)
        for zz in (back+.23, front-.23):
            self.member('sill', -lower-.23, lower+.23, .38, .58, zz-.16, zz+.16)
        for j in range(3):
            self.member('pier', door_x-.66, door_x+.66, 0, .19*(j+1),
                        front+.53-(j+1)*.14, front+.53-j*.14, entry_step=j)
        # Alternate which wall carries the projecting log ends at every corner.
        for level, (radius, base, top, dx, head) in enumerate([
                (lower, .58, floor, door_x, .58+1.82), (a, floor, eave, 0, floor+1.95)]):
            course = 0
            for lo, hi in ((base, head), (head, top)):
                count = ceil((hi-lo)/.25)
                for j in range(count):
                    y0, y1 = lo+(hi-lo)*j/count, lo+(hi-lo)*(j+1)/count
                    lap = .13 if course%2 else -.105
                    shade = self.pick(f'log:{level}:{course}', (-7, 0, 6))
                    self.PALETTE['log'] = tuple(c+shade for c in timber)+(255,)
                    self.member('log', -radius-lap, radius+lap, y0, y1, back-.105, back+.105, level=level)
                    segments = [(-radius-lap, radius+lap)] if lo >= head else [
                        (-radius-lap, dx-DOOR/2), (dx+DOOR/2, radius+lap)]
                    for u, v in segments:
                        self.member('log', u, v, y0, y1, front-.105, front+.105, level=level, facade=True)
                    for s in (-1, 1):
                        self.member('log', s*radius-.105, s*radius+.105,
                                    y0, y1, back+.105 if course%2 else back-.13,
                                    front-.105 if course%2 else front+.13, level=level)
                    course += 1
        bays = ceil(2*a/1.75)
        for i in range(bays+1):
            xx = -a+2*a*i/bays
            self.member('joist', xx-.075, xx+.075, floor-.29, floor-.075, back, deck)
        boards = ceil(2*a/.23)
        for i in range(boards):
            self.member('deck', -a+2*a*i/boards, -a+2*a*(i+1)/boards,
                        floor-.075, floor, back, deck)
        # The offset stair ends beside the central upper doorway; mirror without rebuilding the plan.
        run = a-.15
        stair_width = .88
        zs = deck-.22
        n = ceil(floor/.195)
        for j in range(n):
            xa, xb = sorted((stair*run*(1-j/n), stair*run*(1-(j+1)/n)))
            y = floor*(j+1)/n
            self.member('tread', xa, xb, y-.065, y, zs, zs+stair_width, step=j)
        for zz in (zs+.075, zs+stair_width-.075):
            self.mesh('stringer', hull([(xx, yy+dy, zz+dz)
                                       for xx, yy in ((stair*run, .12), (0, floor-.07))
                                       for dy in (-.12, 0) for dz in (-.055, .055)]))
        zz = zs+stair_width-.075
        self.mesh('rail', hull([(xx, yy+dy, zz+dz)
                                for xx, yy in ((stair*run, .96), (0, floor+.92))
                                for dy in (-.08, 0) for dz in (-.04, .04)]))
        for fraction in (.03, .36, .68, .97):
            xx = stair*run*(1-fraction)
            yy = floor*fraction
            self.member('baluster', xx-.035, xx+.035, yy, yy+.89, zz-.032, zz+.032)
        # Front guard has a single gate where the top step overlaps the deck.
        gate = .99
        for u, v in [(-a, min(0, stair*gate)), (max(0, stair*gate), a)]:
            self.member('rail', u, v, floor+.88, floor+.99, deck-.14, deck)
            count = ceil((v-u)/.17)
            for j in range(1, count):
                xx = u+(v-u)*j/count
                self.member('baluster', xx-.025, xx+.025, floor, floor+.88, deck-.105, deck-.035)
            for xx in (u, v):
                self.member('post', xx-.067, xx+.067, floor-.08, eave-.22, deck-.15, deck)
        for xx in (-a, a):
            self.member('rail', xx-.05, xx+.05, floor+.88, floor+.99, front+.105, deck-.15)
        # Close the log rooms below the sloping roof; the gallery itself remains open.
        roof_eave = eave+.26

        def ceiling(zz):
            outer = -z if zz < ridge else z
            return self.h-.13-(self.h-roof_eave)*abs(zz-ridge)/abs(outer-ridge)

        for zz in (back, front):
            for i in range(bays):
                self.mesh('gable', hull([(xx, yy, u) for xx in (-a+2*a*i/bays, -a+2*a*(i+1)/bays)
                                         for u in (zz-.085, zz+.085) for yy in (eave, ceiling(u))]))
        joints = sorted({-a, stair*gate, 0., a} | {
            i*a/ceil(a/3) for i in range(-ceil(a/3)+1, ceil(a/3))
            if abs(i*a/ceil(a/3)) > gate})
        for left, right in zip(joints, joints[1:]):
            self.mesh('joist', hull([(xx, yy, u) for xx in (left, right) for u in (deck-.15, deck)
                                     for yy in (eave-.22, ceiling(u))]))
        for xx in joints:
            if xx not in (-a, stair*gate, 0., a):
                self.member('post', xx-.067, xx+.067, floor-.075, eave-.22, deck-.15, deck)
        for s in (-1, 1):
            for edge in (back, front):
                count = ceil(abs(edge-ridge)/.19)
                for i in range(count):
                    za, zb = [edge+(ridge-edge)*k/count for k in (i, i+1)]
                    self.mesh('gable', hull([(s*a+dx, y, zz) for dx in (-.085, .085)
                                            for zz in (za, zb) for y in (eave, ceiling(zz))]))
        for s in (-1, 1):
            self.roof_plane('cover', [(-x, roof_eave, s*z), (x, roof_eave, s*z),
                                      (x, self.h, ridge), (-x, self.h, ridge)],
                            thickness=.055, course=.25 if silver else .32,
                            piece=.27 if silver else .49, rafter='rafter', face=s)
        return self.document(dict(upper_floor=floor, stair_side=stair, door_width=DOOR))


def build_document(request):
    return Loft(request).compose()


random_controls = controls_for(sys.modules[__name__])


def rule_checks(document, form):
    floor, _, side = Loft(document.request).layout()
    treads = sorted((p for p in document.placements if p.role == 'tread'), key=lambda p: p.parameters['step'])
    valid = (len(treads) == ceil(floor/.195) and side*treads[0].position[0] > 0
             and abs(treads[-1].position[1]+treads[-1].dimensions[1]/2-floor) < 1e-7
             and all(a.position[1] < b.position[1] and side*(a.position[0]-b.position[0]) > 0
                     for a, b in zip(treads, treads[1:])))
    yield ('loft_gallery_access', valid, 'The exterior stair reaches the gallery floor.',
           'The stair does not make a continuous climb to the gallery.', [])
    blocked = [p.id for p in document.placements if p.parameters.get('facade')
               and p.parameters['level'] == 1 and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7
               and p.position[1]-p.dimensions[1]/2 < floor+1.95-1e-7]
    yield ('loft_upper_door', not blocked, 'The gallery doorway is clear.',
           'A log crosses the gallery doorway.', blocked)
