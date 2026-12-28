"""Mid-century island-platform canopy with a continuous central rain valley."""
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('butterfly', '1.0.0', 'Modernist Butterfly Canopy Architect')
PRODUCT = STYLE = 'modernist-butterfly-platform'
SIZE = dict(width=(5., 9.), height=(3.8, 6.), depth=(8., 30.))
PROFILES = ('low-wings', 'steep-wings')
VARIANTS = ('ivory-concrete-and-copper', 'grey-concrete-and-lead')
KINDS = dict(platform='floor', pier='column', head='beam', arm='beam', deck='roof',
             pan='roof', seam='roof', gutter='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Mid-century island platform with cantilevered butterfly wings.',
                       (7., 4.6, 16.), VARIANTS, KINDS, size=SIZE,
                       lines={'wing-profile': PROFILES})}
VALLEY = .24
FALL = .005
SHEET = .003


class Butterfly(Composer):
    module = sys.modules[__name__]
    SIZE = (3.8, 30.)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        half, end = self.w/2, self.d/2
        frames = ceil((self.d-1.4)/(3.5*self.vary('frame-spacing', .08)))+1
        stations = [-end+.7+(self.d-1.4)*i/(frames-1) for i in range(frames)]
        pitch = .14 if verse(self.request)['wing-profile'] == PROFILES[0] else .27
        # Preserve the circulation headroom under the central haunches.
        rise = min(pitch*(half-VALLEY), self.h-2.95)
        return stations, rise

    def substance(self, role, kind):
        if role in ('pan', 'seam', 'gutter'):
            return 'copper-sheet' if self.variant == VARIANTS[0] else 'lead-sheet'
        return 'cast-concrete'

    def compose(self):
        stations, rise = self.layout()
        x, z = self.w/2, self.d/2
        copper = self.variant == VARIANTS[0]
        body = (214, 202, 174, 255) if copper else (156, 162, 165, 255)
        metal = (83, 133, 116, 255) if copper else (91, 103, 115, 255)
        self.PALETTE = dict.fromkeys(KINDS, body)
        self.PALETTE.update(pan=metal, gutter=metal, seam=metal, platform=(117, 113, 104, 255))
        self.slab('platform', -x, x, -z, z, 0, .16, module=.95)

        def roof(u):
            return self.h-.025-rise*(x-abs(u))/(x-VALLEY)

        def prism(role, a, b, c, d, bottom, top, **tags):
            self.mesh(role, hull([(u, level(u, v), v) for u in (a, b) for v in (c, d)
                                  for level in (bottom, top)]), **tags)

        valley = roof(VALLEY)
        def invert(u, v):
            return valley-.10+FALL*v

        for frame, at in enumerate(stations):
            self.member('pier', -.18, .18, .16, valley-.54, at-.18, at+.18, frame=frame)
            prism('head', -VALLEY, VALLEY, at-.22, at+.22,
                  lambda u, v: valley-.54, lambda u, v: invert(u,v)-SHEET, frame=frame)
            for side in (-1, 1):
                a, b = sorted((side*VALLEY, side*(x-.10)))
                prism('arm', a, b, at-.18, at+.18,
                      lambda u, v: roof(u)-.54+.30*(abs(u)-VALLEY)/(x-.10-VALLEY),
                      lambda u, v: roof(u)-.14, frame=frame, side=side)

        cuts = [-z, *stations, z]
        for a, b in ((-x, -VALLEY), (VALLEY, x)):
            for c, d in zip(cuts, cuts[1:]):
                prism('deck', a, b, c, d, lambda u,v: roof(u)-.14, lambda u,v: roof(u)-SHEET)
            pans = _bond(-z, z, ceil(self.d/.56), False)
            for c, d in pans:
                prism('pan', a, b, c, d, lambda u,v: roof(u)-SHEET, lambda u,v: roof(u))
                edge = min(c+.006, d)
                prism('seam', a, b, c, edge, lambda u,v: roof(u), lambda u,v: roof(u)+.025)

        # Three folded strips per length: invert plus two upstands. Open
        # ends expose the low-end outlet; no downpipe or hydraulic simulation.
        for segment, (c, d) in enumerate(zip(cuts, cuts[1:])):
            prism('gutter', -VALLEY, VALLEY, c, d, lambda u,v: invert(u,v)-SHEET,
                  invert, segment=segment, part='invert')
            for side in (-1, 1):
                a, b = sorted((side*VALLEY, side*(VALLEY-.025)))
                prism('gutter', a, b, c, d, invert, lambda u,v: valley,
                      segment=segment, part='left' if side < 0 else 'right')
        return self.document(dict(frame_count=len(stations), wing_rise=rise, gutter_fall=FALL,
                                  outlet='negative-z'))


def build_document(request):
    return Butterfly(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'cast-concrete', 'copper-sheet', 'lead-sheet'}


def rule_checks(document, form):
    model = Butterfly(document.request)
    stations, rise = model.layout()
    valley = model.h-.025-rise
    expected = {(i, role, side) for i in range(len(stations))
                for role, sides in (('pier', (None,)), ('head', (None,)), ('arm', (-1, 1)))
                for side in sides}
    seen, misplaced = set(), []
    for p in document.placements:
        if p.role not in ('pier', 'head', 'arm'):
            continue
        frame, side = (p.parameters.get(key) for key in ('frame', 'side'))
        key = frame, p.role, side
        x = side*(VALLEY+model.w/2-.10)/2 if side in (-1, 1) else 0.
        low = {'pier': .16, 'head': valley-.54, 'arm': valley-.54}[p.role]
        if (key not in expected or key in seen or abs(p.position[0]-x) > 1e-5
                or abs(p.position[2]-stations[frame]) > 1e-5
                or abs(p.position[1]-p.dimensions[1]/2-low) > 1e-5):
            misplaced.append(p.id)
        seen.add(key)
    yield ('complete_spine_frames', seen == expected and not misplaced,
           'Each spine pier supports a head and paired wings.', 'Missing or misplaced spine members.', misplaced)
    cuts = [-model.d/2, *stations, model.d/2]
    expected = {(i, part) for i in range(len(cuts)-1) for part in ('invert', 'left', 'right')}
    seen, misplaced = set(), []
    for p in document.placements:
        if p.role != 'gutter':
            continue
        i, part = (p.parameters.get(key) for key in ('segment', 'part'))
        key = i, part
        if key not in expected or key in seen:
            misplaced.append(p.id)
        else:
            a, b = cuts[i:i+2]
            center = (a+b)/2
            bottom = valley-.10+FALL*a
            top = valley-.10+FALL*b if part == 'invert' else valley
            if part == 'invert':
                bottom -= SHEET
            x = {'invert': 0., 'left': -VALLEY+.0125, 'right': VALLEY-.0125}[part]
            width = 2*VALLEY if part == 'invert' else .025
            if any(abs(u-v) > 1e-5 for u,v in ((p.position[0], x), (p.dimensions[0], width),
                                                      (p.position[2], center), (p.dimensions[2], b-a),
                                                      (p.position[1], (top+bottom)/2),
                                                      (p.dimensions[1], top-bottom))):
                misplaced.append(p.id)
        seen.add(key)
    yield ('continuous_valley', seen == expected and not misplaced, 'The gutter runs to the low end.',
           'Missing or misplaced gutter strips.', misplaced)
