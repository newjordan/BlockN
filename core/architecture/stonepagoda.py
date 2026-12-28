"""Korean granite pagoda: a solid, diminishing stack of stone roofs and bodies."""
from math import ceil
import sys

from .historic import extent, hull
from .masonry import MAX_COURSE
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('stonepagoda', '1.0.0', 'Korean Granite Pagoda Architect')
PRODUCT = STYLE = 'korean-granite-pagoda'
VARIANTS = ('pale-granite', 'weathered-granite')
STACKS = ('three-roofs', 'five-roofs')
KINDS = dict(footing='foundation', podium='foundation', body='wall',
             register='trim', eave='roof', roof='roof', finial='trim')
DEFAULT_SUBSTANCE = 'granite'
FORMS = {PRODUCT: form(PRODUCT, 'Diminishing granite roofs over a double stylobate.',
                       (4., 7., 4.), VARIANTS, KINDS, lines={'stack': STACKS},
                       size=dict(width=(2.6, 6.), height=(4., 11.), depth=(2.6, 6.)),
                       ratios={'depth/width': (.9, 1.11), 'height/width': (1.35, 2.15)})}
random_controls = controls_for(sys.modules[__name__])


class StonePagoda(Poem):
    module = sys.modules[__name__]
    SIZE = (2.6, 11.)

    def compose(self):
        warm = self.variant == VARIANTS[1]
        stone = (153, 137, 113) if warm else (177, 176, 166)
        tones = dict(footing=-17, podium=-5, body=8, register=2, eave=-12, roof=-3, finial=4)
        self.PALETTE = {role: tuple(c + offset for c in stone) + (255,)
                        for role, offset in tones.items()}
        n = 3 if self.line('stack') == STACKS[0] else 5
        taper = .87 * self.vary('tier-taper', .022)

        def course(role, lo, hi, bottom, top=None, **tags):
            # Partition the whole course into matching ashlar cells on each face.
            top = bottom if top is None else top
            nx = max(1, ceil(self.w * max(bottom, top) / 1.18))
            nz = max(1, ceil(self.d * max(bottom, top) / 1.18))
            for i in range(nx):
                for j in range(nz):
                    a, b = i/nx-.5, (i+1)/nx-.5
                    c, d = j/nz-.5, (j+1)/nz-.5
                    if bottom == top:
                        self.member(role, a*self.w*bottom, b*self.w*bottom, lo, hi,
                                    c*self.d*bottom, d*self.d*bottom, **tags)
                    else:
                        self.mesh(role, hull([(x*self.w*s, y, z*self.d*s)
                                              for y, s in ((lo, bottom), (hi, top))
                                              for x in (a, b) for z in (c, d)]), **tags)

        h = self.h
        for role, a, b, scale in [('footing', 0, .035, 1), ('podium', .035, .092, .91),
                                  ('footing', .092, .116, .96), ('podium', .116, .17, .77),
                                  ('register', .17, .19, .84)]:
            course(role, a*h, b*h, scale)
        weights = [taper**i for i in range(n)]
        y = .19*h
        for tier, scale in enumerate(weights):
            rise = .71*h*scale/sum(weights)
            body = .51*scale
            tags = dict(tier=tier)
            # Three corbelled registers under the broad, sloping roof stone.
            lifts = ceil(.49*rise/MAX_COURSE)
            for lift in range(lifts):
                course('body', y+.49*rise*lift/lifts, y+.49*rise*(lift+1)/lifts, body,
                       course=lift, **tags)
            for k, s in enumerate((.54, .60, .67)):
                course('register', y+(.49+.05*k)*rise, y+(.54+.05*k)*rise, s*scale, **tags)
            course('eave', y+.64*rise, y+.73*rise, .78*scale, **tags)
            course('roof', y+.73*rise, y+rise, .78*scale, .57*scale, **tags)
            y += rise
        for a, b, width, end in ((.90, .921, .42, .42), (.921, .946, .35, .25),
                                  (.946, .964, .19, .19), (.964, 1., .24, .055)):
            course('finial', a*h, b*h, width*weights[-1], end*weights[-1])
        return self.document(dict(roof_tiers=n, taper=taper))


def build_document(request):
    return StonePagoda(request).compose()


def rule_checks(document, _form):
    n = 3 if StonePagoda(document.request).line('stack') == STACKS[0] else 5
    tiers = [[p for p in document.placements if p.role == 'roof' and p.parameters.get('tier') == i]
             for i in range(n)]
    complete = all(tiers) and sum(map(len, tiers)) == sum(p.role == 'roof' for p in document.placements)
    boxes = [extent(tier) for tier in tiers if tier]
    diminishing = complete and all((b[1]-b[0])[0] < (a[1]-a[0])[0] and b[0][1] > a[1][1]
                                    for a, b in zip(boxes, boxes[1:]))
    yield ('diminishing_roofs', diminishing, 'Each successive roof is higher and narrower.',
           'Roof tiers are missing, out of order or not diminishing.', [])
