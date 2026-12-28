"""Opus africanum: dressed stone chains enclosing panels of smaller masonry."""
from math import ceil
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, verse

ARCHITECT = ArchitectInfo('africanum', '1.0.0', 'Roman Opus Africanum Masonry Architect')
PRODUCT = STYLE = 'roman-opus-africanum-wall'
SIZE = dict(width=(2.8, 10.0), height=(1.6, 4.0), depth=(.38, .72))
VARIANTS = ('limestone-and-tuff', 'sandstone-and-basalt')
PROFILES = ('close-chains', 'open-chains')
KINDS = dict(orthostat='wall', binder='wall', infill='wall', backing='wall', coping='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Vertical ashlar chains with alternating upright and transverse stones.',
                       (5.4, 2.6, .52), VARIANTS, KINDS, size=SIZE,
                       lines={'chain-spacing': PROFILES}, reroll_precision=dict.fromkeys(SIZE, 2))}
CAP = .16
POST = .30
BINDER = .56
SKIN = .13


class Africanum(Composer):
    module = sys.modules[__name__]
    SIZE = (.38, 10.)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        profile = verse(self.request)['chain-spacing']
        pitch = (1.18 if profile == PROFILES[0] else 1.85)*self.vary('chain-pitch', .08)
        span = self.w-BINDER
        bays = ceil(span/pitch)
        chains = [-span/2+span*i/bays for i in range(bays+1)]
        lifts = ceil((self.h-CAP)/.76)
        return chains, lifts

    def substance(self, role, kind):
        if role == 'backing':
            return 'lime-mortar'
        pale = self.variant == VARIANTS[0]
        if role == 'infill':
            return 'tuff' if pale else 'basalt'
        return 'limestone' if pale else 'sandstone'

    def compose(self):
        chains, lifts = self.layout()
        z = self.d/2
        pale = self.variant == VARIANTS[0]
        ashlar = (207, 193, 164, 255) if pale else (189, 134, 98, 255)
        rubble = (139, 116, 93) if pale else (94, 91, 87)
        self.PALETTE = dict.fromkeys(('orthostat', 'binder', 'coping'), ashlar)
        self.PALETTE['backing'] = (167, 153, 130, 255)
        lift = (self.h-CAP)/lifts
        for j in range(lifts):
            for band, role, width, low, high in (
                (0, 'orthostat', POST, j*lift, (j+1)*lift-.16),
                (1, 'binder', BINDER, (j+1)*lift-.16, (j+1)*lift),
            ):
                spans = [(x-width/2, x+width/2) for x in chains]
                for i, (a, b) in enumerate(spans):
                    self.member(role, a, b, low, high, -z, z, chain=i, lift=j,
                                construction='dressed ashlar chain', unit=role)
                gaps = zip([-self.w/2]+[b for a, b in spans], [a for a, b in spans]+[self.w/2])
                for bay, (a, b) in enumerate(gaps):
                    if b-a < 1e-8:  # terminal binders close the end returns
                        continue
                    self.panel(a, b, low, high, z, rubble, bay, j, band)
        for i, (a, b) in enumerate(_bond(-self.w/2, self.w/2, ceil(self.w/.62), True)):
            self.member('coping', a, b, self.h-CAP, self.h, -z, z, stone=i,
                        construction='dressed ashlar coping')
        return self.document(dict(chains=len(chains), lifts=lifts, binder_width=BINDER,
                                  upright_width=POST, facing_depth=SKIN))

    def panel(self, a, b, low, high, z, rubble, bay, lift, band):
        # Recess the mortar bed behind both faces; then fit small, staggered
        # facing stones with visible joints. Through-stones interrupt the panels.
        for row, (y0, y1) in enumerate(_bond(low, high, ceil((high-low)/.145), False)):
            self.member('backing', a, b, y0, y1, -z+SKIN, z-SKIN, unit='mortar_bed',
                        bay=bay, lift=lift, band=band, course=row)
            for face in (-1, 1):
                bed0, bed1 = sorted((face*(z-SKIN), face*(z-.024)))
                for a0, a1 in ((y0, y0+.004), (y1-.004, y1)):
                    self.member('backing', a, b, a0, a1, bed0, bed1, unit='bed_joint')
                pitch = .26*self.vary(f'panel-{bay}-{lift}-{band}-{row}-{face}', .18)
                for i, (x0, x1) in enumerate(_bond(a, b, ceil((b-a)/pitch), (row+lift+face) % 2)):
                    for a0, a1 in ((x0, x0+.004), (x1-.004, x1)):
                        self.member('backing', a0, a1, y0+.004, y1-.004, bed0, bed1, unit='head_joint')
                    tone = (i*17+row*11+bay*7+lift*13+face*3) % 25
                    self.PALETTE['infill'] = tuple(c+tone for c in rubble)+(255,)
                    z0, z1 = sorted((face*(z-SKIN), face*(z-.01)))
                    self.member('infill', x0+.004, x1-.004, y0+.004, y1-.004, z0, z1,
                                bay=bay, lift=lift, band=band, course=row, face=face, unit='rubble')


def build_document(request):
    return Africanum(request).compose()


def random_controls(product, rng):
    return {key: rng.uniform(*span) for key, span in SIZE.items()}


def substances_for(form):
    return {'limestone', 'tuff', 'sandstone', 'basalt', 'lime-mortar'}


def rule_checks(document, form):
    expected = {p.id: p for p in Africanum(document.request).compose().placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('africanum_fitted_members', not bad and len(actual) == len(document.placements),
           'The alternating stone chains and their fitted panels are complete.',
           'A chain, panel or coping member is missing, duplicated or altered.', bad)
