"""Toba Batak-inspired ruma: a raised framed dwelling with outward-raked gables."""
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('batak', '1.0.0', 'Toba Batak Ruma Architect')
PRODUCT = STYLE = 'toba-batak-ruma'
SIZE = dict(width=(5., 8.), height=(6.8, 9.), depth=(8., 15.))
PROFILES = ('restrained-rake', 'deep-rake')
VARIANTS = ('ebony-red-ijuk', 'weathered-wood-ijuk')
KINDS = dict(pad='foundation', post='column', tie='beam', floor='floor', plank='wall',
             stair='stair', gable='wall', inlay='ornament', rafter='beam', thatch='roof', ridge='roof')
SUBSTANCES = {**dict.fromkeys(KINDS, 'hardwood'), 'pad': 'granite',
              'thatch': 'thatch', 'ridge': 'thatch'}
FORMS = {PRODUCT: form(PRODUCT, 'A raised Toba Batak dwelling with paired raking gables and a saddle roof.',
                       (6.2, 7.8, 10.), VARIANTS, KINDS, size=SIZE, lines={'gable': PROFILES})}


class Batak(Composer):
    module = sys.modules[__name__]
    SIZE = (5., 15.)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        rake = .94 if verse(self.request)['gable'] == PROFILES[1] else .49
        weathered = self.variant == VARIANTS[1]
        timber = (127, 100, 76, 255) if weathered else (78, 45, 34, 255)
        self.PALETTE = dict.fromkeys(KINDS, timber)
        self.PALETTE.update(pad=(111, 109, 102, 255), gable=(117, 62, 44, 255),
                            inlay=(225, 183, 120, 255) if weathered else (226, 223, 192, 255),
                            ridge=(53, 48, 42, 255))
        x, z = w/2-.54, d/2-1.54
        sill, plate = 1.26, 3.8
        n = ceil(2*z/self.pick('frame-span', (1.8, 1.95, 2.12)))
        for i in range(n+1):
            a = (z-.14)*(2*i/n-1)
            for b in (-x+.15, x-.15):
                self.member('pad', b-.23,b+.23,0,.19,a-.23,a+.23)
                self.member('post', b-.13,b+.13,.19,1.07,a-.13,a+.13)
            self.member('tie',-x,x,1.07,1.20,a-.09,a+.09)
        for b in (-x+.15,x-.15):
            self.member('tie',b-.10,b+.10,.94,1.07,-z,z)
        for a,b in _bond(-x,x,ceil(2*x/.22),False):
            self.member('floor',a,b,1.20,sill,-z,z)
        for a,b in _bond(-z+.07,z-.07,ceil(2*z/.24),False):
            for l,r in ((-x,-x+.07),(x-.07,x)):
                self.member('plank',l,r,sill,plate,a,b)
        for end in (-1,1):
            c,e = sorted((end*z,end*(z-.07)))
            spans = [(-x,x,sill)] if end == 1 else [(-x,-.46,sill),(-.46,.46,3.14),(.46,x,sill)]
            for l,r,y in spans:
                for a,b in _bond(l,r,ceil((r-l)/.23),False):
                    self.member('plank',a,b,y,plate,c,e)
        for i in range(1,8):
            y = sill*i/7
            a = -z-1.26+i*.18
            self.member('stair',-.47,.47,y-.12,y,a-.18,a)
        for b in (-.39,.39):
            self.mesh('stair', hull([(b+u,y+v,a) for u in (-.04,.04) for v in (-.09,0)
                                     for y,a in ((.09,-z-1.26),(sill-.12,-z))]))

        # A saddle ridge rises at both ends; the eave stays low. Lapped roofing
        # strips follow straight frame-to-frame chords rather than a smooth shell.
        half = w/2
        def roof(b,a):
            ridge = h-.08-self.vary('saddle-sag',.12)*.92*(1-(2*a/d)**2)
            return ridge+(plate+.21-ridge)*abs(b)/half

        def panel(role,l,r,a,b,drop,thick,**tags):
            self.mesh(role,hull([(u,roof(u,v)-drop-t,v) for u in (l,r) for v in (a,b)
                                 for t in (0,thick)]), **tags)

        strips = ceil(half/.42)
        spans = ceil(d/1.05)
        for i,(a,b) in enumerate(_bond(-d/2,d/2,spans,False)):
            for side in (-1,1):
                for j in range(strips):
                    l,r = sorted((side*half*j/strips,side*half*min(1,(j+1.14)/strips)))
                    panel('thatch',l,r,a,b,j*.004,.054, course=j, bay=i)
                l,r = sorted((0,side*.11))
                panel('ridge',l,r,a,b,-.08,.105,bay=i)
        for i in range(spans+1):
            a = -d/2+d*i/spans
            for l,r in ((-half,0),(0,half)):
                panel('rafter',l,r,max(-d/2,a-.055),min(d/2,a+.055),.072,.135)

        # The end screens lean out from the plate. Tapered tiers are cut to
        # the roof section at each height, then receive separate applied inlays.
        crown = roof(0,z)-.24
        for end in (-1,1):
            for j,(y,v) in enumerate(_bond(plate,crown,ceil((crown-plate)/.22),False)):
                def face(a):
                    return end*(z+rake*(a-plate)/(crown-plate))

                def reach(a):
                    return min(x,x*(crown-a)/(crown-plate))

                self.mesh('gable', hull([(u,a,face(a)-end*t) for a in (y,v)
                                         for u in (-reach(a),reach(a)) for t in (0,.074)]),
                          end=end, tier=j)
                if j % 2 == 1:
                    mid = (y+v)/2
                    for b in (-.6*reach(v),0,.6*reach(v)) if reach(v)>.28 else (0,):
                        self.mesh('inlay', hull([(u,a,face(a)+end*t)
                                                 for u,a in ((b-.08,mid),(b,mid-.055),
                                                             (b+.08,mid),(b,mid+.055))
                                                 for t in (0,.009)]), end=end)
        return self.document({'support_frames': n+1, 'gable_rake': rake})


def substances_for(form):
    return set(SUBSTANCES.values())


def build_document(request):
    return Batak(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    screens = {end: sorted((p for p in document.placements if p.role == 'gable'
                           and p.parameters['end'] == end), key=lambda p: p.position[1])
               for end in (-1,1)}
    good = all(len(parts) > 2 and all(abs(b.position[2]) > abs(a.position[2])
               and b.dimensions[0] < a.dimensions[0] for a,b in zip(parts,parts[1:]))
               for parts in screens.values())
    yield ('batak_raking_screens', good, 'Both gables taper and rake outward.',
           'A gable is missing or fails to taper and rake outward.',
           [p.id for parts in screens.values() for p in parts])
