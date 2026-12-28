"""Alpine road shelter: uphill retaining wall, downhill daylight bays, clear carriageway."""
from collections import Counter
from math import ceil
import sys

from .historic import oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('avalanchegallery', '1.0.0', 'Alpine Avalanche Gallery Architect')
PRODUCT = STYLE = 'alpine-avalanche-road-gallery'
VARIANTS = ('board-formed-grey', 'warm-aggregate')
SUPPORTS = ('upright-piers', 'raked-piers')
SIZE = dict(width=(8., 13.), height=(5.8, 8.), depth=(12., 64.))
KINDS = dict(footing='foundation', retaining_wall='wall', pier='column',
             roof_slab='roof', guard='wall')
DEFAULT_SUBSTANCE = 'cast-concrete'
FORMS = {PRODUCT: form(PRODUCT, 'An open-sided road gallery beneath a downhill-sloping concrete deck.',
                       (9., 6.5, 24.), VARIANTS, KINDS, size=SIZE, lines={'supports': SUPPORTS})}
random_controls = controls_for(sys.modules[__name__])
BASE, ROOF, PIER, WALL = .25, .42, .46, .64


class AvalancheGallery(Poem):
    module = sys.modules[__name__]
    SIZE = (5.8, 64.)

    def layout(self):
        bays = ceil(self.d/(4.1*self.vary('frame-pitch', .12)))
        # Rise toward the uphill wall without compromising the minimum 4.5 m headroom.
        drop = .46*self.vary('deck-fall', .15)
        rake = .34 if self.line('supports') == SUPPORTS[1] else 0.
        return bays, drop, rake

    def compose(self):
        bays, drop, rake = self.layout()
        warm = self.variant == VARIANTS[1]
        concrete = (180, 156, 126, 255) if warm else (162, 167, 164, 255)
        dark = (127, 104, 80, 255) if warm else (108, 116, 115, 255)
        self.PALETTE = dict.fromkeys(KINDS, concrete)
        self.PALETTE.update(footing=dark, guard=dark, retaining_wall=dark)
        left, right = -self.w/2, self.w/2
        eave = self.h-drop

        def soffit(x):
            return eave-ROOF+(x-left)*drop/self.w

        def profile(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0., (a+b)/2), **tags)

        def support(role, a, b, x0, x1, drift=0., **tags):
            profile(role, [(x0, BASE), (x1, BASE), (x1+drift, soffit(x1+drift)),
                           (x0+drift, soffit(x0+drift))], a, b, **tags)

        stations = [self.d*(i/bays-.5) for i in range(bays+1)]
        toe = left+.18
        pier_ranges = [(max(stations[0], z-PIER/2), min(stations[-1], z+PIER/2))
                       for z in stations]
        # Keep full-width piers at the ends, flush with the roof rather than half-cut.
        pier_ranges[0] = (stations[0], stations[0]+PIER)
        pier_ranges[-1] = (stations[-1]-PIER, stations[-1])
        for i, (a, b) in enumerate(pier_ranges):
            support('pier', a, b, toe, toe+PIER, rake, frame=i)
        for i, (a, b) in enumerate(zip(stations, stations[1:])):
            self.member('footing', left, left+1.05, 0., BASE, a, b, bay=i, side='valley')
            self.member('footing', right-.90, right, 0., BASE, a, b, bay=i, side='slope')
            support('retaining_wall', a, b, right-WALL, right, bay=i)
            profile('roof_slab', [(left, soffit(left)), (right, soffit(right)),
                                  (right, self.h), (left, eave)], a, b, bay=i)
            self.member('guard', toe+.08, toe+.25, BASE, BASE+.70,
                        pier_ranges[i][1], pier_ranges[i+1][0], bay=i)
        return self.document(dict(bays=bays, deck_fall=drop, pier_rake=rake,
                                  minimum_headroom=soffit(left)-BASE,
                                  carriageway_width=self.w-1.95))


def build_document(request):
    return AvalancheGallery(request).compose()


def rule_checks(document, _form):
    gallery = AvalancheGallery(document.request)
    bays, drop, _ = gallery.layout()
    for role, key, count in (('pier', 'frame', bays+1), ('roof_slab', 'bay', bays),
                             ('retaining_wall', 'bay', bays), ('guard', 'bay', bays)):
        actual = Counter(p.parameters.get(key) for p in document.placements if p.role == role)
        yield (role+'_rhythm', actual == dict.fromkeys(range(count), 1),
               f'Every station has its {role}.', f'A {role} is missing or duplicated.', [])
    # Test the declared carriageway prism against actual member bounds.
    left, right = -gallery.w/2+1.05, gallery.w/2-.90
    blockers = [p.id for p in document.placements
                if p.position[0]+p.dimensions[0]/2 > left+1e-7
                and p.position[0]-p.dimensions[0]/2 < right-1e-7
                and p.position[1]-p.dimensions[1]/2 < BASE+4.5-1e-7
                and p.position[1]+p.dimensions[1]/2 > BASE+1e-7]
    yield ('clear_carriageway', not blockers and gallery.h-drop-ROOF-BASE >= 4.5,
           'The carriageway is open end to end.', 'A member blocks the road clearance.', blockers)
