"""Medieval straight curtain crown with crenels and inward-splayed merlon loops."""
from math import ceil
import sys

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, verse

ARCHITECT = ArchitectInfo('battlement', '1.0.0', 'Medieval Splayed Battlement Architect')
PRODUCT = STYLE = 'medieval-splayed-battlement'
SIZE = dict(width=(3.6, 15.), height=(2.5, 6.), depth=(1.45, 2.8))
VARIANTS = ('pale-limestone', 'red-sandstone')
PROFILES = ('narrow-reveal', 'wide-reveal')
KINDS = dict(curtain='wall', flags='floor', breastwork='wall',
             jamb='wall', lintel='wall', coping='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Crenellated castle wall-walk with inward-splayed slit merlons.',
                       (7.2, 3.6, 1.9), VARIANTS, KINDS, size=SIZE,
                       lines={'loop-profile': PROFILES}, reroll_precision=dict.fromkeys(SIZE, 2))}
PARAPET_DEPTH = .46
SILL = .67
HEAD = 1.29
CROWN = 1.52
CAP = .10


class Battlement(Composer):
    module = sys.modules[__name__]
    SIZE = (1.45, 15.)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        count = ceil(self.w / (2.2 * self.vary('bay-pitch', .08)))
        pitch = self.w / count
        gap = .57 * self.vary('crenel-width', .10)
        merlons = [(i*pitch-self.w/2+gap/2, (i+1)*pitch-self.w/2-gap/2) for i in range(count)]
        light = .055 * self.vary('slit-width', .12)
        reveal = .20 if verse(self.request)['loop-profile'] == PROFILES[0] else .31
        return merlons, light, reveal

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        merlons, light, reveal = self.layout()
        end, front, back = self.w/2, -self.d/2, self.d/2
        rear = front+PARAPET_DEPTH
        walk = self.h-CROWN
        red = self.variant == VARIANTS[1]
        base = (156, 105, 83, 255) if red else (183, 171, 145, 255)
        trim = (198, 133, 102, 255) if red else (217, 204, 173, 255)
        self.PALETTE = dict.fromkeys(KINDS, base)
        self.PALETTE.update(dict.fromkeys(('jamb', 'lintel', 'coping', 'flags'), trim))

        def course(role, a, b, y0, y1, z0, z1, **tags):
            self.ashlar(role, ((a+b)/2, (y0+y1)/2, (z0+z1)/2),
                        (b-a, y1-y0, z1-z0), **tags)

        course('curtain', -end, end, 0, walk-.14, front, back)
        self.slab('flags', -end, end, rear, back, walk-.14, walk, module=.69)
        course('breastwork', -end, end, walk-.14, walk+SILL, front, rear)
        for bay, (a, b) in enumerate(merlons):
            centre = (a+b)/2
            # Cut the sloping reveal into liftable jamb stones; a fixed margin
            # of dressed stone remains beside the interior mouth on both sides.
            for side in (-1, 1):
                edge = a if side < 0 else b
                slit = centre+side*light

                def splay(vertices):
                    vertices = vertices.copy()
                    v = (vertices[:, 2]-front)/PARAPET_DEPTH
                    u = (vertices[:, 0]-edge)/(slit-edge)
                    vertices[:, 0] += side*(reveal-light)*u*v
                    return vertices

                x0, x1 = sorted((edge, slit))
                course('jamb', x0, x1, walk+SILL, walk+HEAD, front, rear,
                       warp=splay, axis='x', bay=bay, side=side)
            self.member('lintel', a, b, walk+HEAD, self.h-CAP, front, rear,
                        bay=bay, unit='lintel', construction='dressed ashlar lintel')
            self.slab('coping', a-.04, b+.04, front, rear+.045, self.h-CAP, self.h,
                      module=.85, bay=bay, construction='dressed ashlar coping')
        return self.document(dict(bays=len(merlons), walk_height=walk, sill_above_walk=SILL,
                                  exterior_light=2*light, interior_light=2*reveal))


def build_document(request):
    return Battlement(request).compose()


def random_controls(product, rng):
    return {key: rng.uniform(*span) for key, span in SIZE.items()}


def substances_for(form):
    return {'limestone', 'sandstone'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('battlement_fitted_members', not bad and len(actual) == len(document.placements),
           'The crenels, fitted merlon stones and walk are intact.',
           'A walk or parapet member is missing, duplicated or altered.', bad)
