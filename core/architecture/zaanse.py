"""Zaan-region timber street house with a decorated street-facing gable."""
from math import ceil, sin, pi
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('zaanse', '1.0.0', 'Zaanse Timber House Architect')
PRODUCT = STYLE = 'zaanse-timber-house'
SIZE = dict(width=(5.4, 8.), height=(5.8, 7.6), depth=(7., 13.))
PROFILES = ('plain-verge', 'scalloped-verge')
VARIANTS = ('zaans-green-and-red-tile', 'tar-black-and-blue-tile')
KINDS = dict(plinth='foundation', post='column', tie='beam', weatherboard='wall',
             sash='trim', glazing='window', door='door', verge='trim', tile='roof',
             ridge='roof', rafter='beam')
SUBSTANCES = dict(plinth='fired-clay-brick', tile='clay-roof-tile', ridge='clay-roof-tile', glazing='window-glass')
DEFAULT_SUBSTANCE = 'softwood'
FORMS = {PRODUCT: form(PRODUCT, 'Weatherboarded Zaan-region house with a painted gable verge.',
                       (6.4, 6.5, 9.), VARIANTS, KINDS, size=SIZE, lines={'verge': PROFILES})}
EAVE, DOOR, WINDOW = 3.25, .94, .89


class Zaanse(Composer):
    module = sys.modules[__name__]
    SIZE = (5.4, 13.)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x, z = self.w/2-.18, self.d/2-.20
        count = ceil(2*z/(2.05*self.vary('frame-spacing', .10)))
        return x, z, [-z+2*z*i/count for i in range(count+1)]

    def compose(self):
        x, z, stations = self.layout()
        dark = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (50, 47, 44, 255) if dark else (35, 88, 60, 255))
        self.PALETTE.update(plinth=(129, 73, 55, 255), sash=(240, 233, 204, 255),
                            verge=(240, 233, 204, 255), glazing=(83, 111, 115, 255),
                            tile=(62, 73, 84, 255) if dark else (170, 79, 53, 255))
        self.PALETTE['ridge'] = self.PALETTE['tile']
        self.slab('plinth', -x,x,-z,z,0,.36,module=.44)
        for i, at in enumerate(stations):
            at = min(max(at,-z+.065),z-.065)
            for side in (-1, 1):
                p = side*(x-.125)
                self.member('post',p-.07,p+.07,.36,EAVE,at-.065,at+.065,frame=i)
            self.member('tie',-x+.055,x-.055,EAVE-.19,EAVE,at-.065,at+.065,frame=i)

        def boards(a,b,lo,hi,at,end):
            for j,(y0,y1) in enumerate(_bond(lo,hi,ceil((hi-lo)/.19),False)):
                for l,r in _bond(a,b,ceil((b-a)/2.7),j%2):
                    bounds = (l,r,y0,y1,at-.025,at+.025) if end else (at-.025,at+.025,y0,y1,l,r)
                    self.member('weatherboard',*bounds,course=j,face='front' if end and at < 0 else 'other')

        for s in (-1,1):
            for a,b in zip(stations,stations[1:]):
                boards(a,b,.36,EAVE,s*(x-.024),False)
        boards(-x,x,.36,EAVE,z-.024,True)
        front = -z+.024
        cursor = -x
        for center,width,sill,head in ((-x*.60,WINDOW,1.02,2.52),(0,DOOR,.36,2.46),
                                       (x*.60,WINDOW,1.02,2.52)):
            l,r = center-width/2,center+width/2
            boards(cursor,l,.36,EAVE,front,True)
            boards(l,r,head,EAVE,front,True)
            if sill > .36:
                boards(l,r,.36,sill,front,True)
            self.member('door' if not center else 'glazing',l,r,sill,head,front+.013,front+.04)
            for u,v in ((l,l+.055),(r-.055,r)):
                self.member('sash',u,v,sill,head,front-.045,front+.015)
            for y in ((sill,head-.06) if not center else (sill,(sill+head)/2,head-.06)):
                self.member('sash',l,r,y,y+.06,front-.045,front+.015)
            if center:
                self.member('sash',center-.025,center+.025,sill,head,front-.045,front+.015)
            cursor = r
        boards(cursor,x,.36,EAVE,front,True)

        half, roof_end, peak = self.w/2, self.d/2, self.h-.09
        slope = (peak-EAVE)/half
        # Narrow vertical gable boards, individually cut to the rake.
        for a,b in _bond(-x,x,2*ceil(x/.17),False):
            for end in (-z+.024,z-.024):
                self.mesh('weatherboard',oriented_profile([(a,EAVE),(b,EAVE),
                          (b,peak-slope*abs(b)-.09),(a,peak-slope*abs(a)-.09)],.048,'x',0,end))
        for s in (-1,1):
            self.roof_plane('tile',[(s*half,EAVE,-roof_end),(s*half,EAVE,roof_end),
                                   (0,peak,roof_end),(0,peak,-roof_end)],
                            thickness=.05,course=.28,piece=.24,rafter='rafter',spacing=.63)
        scalloped = verse(self.request)['verge'] == PROFILES[1]
        for a,b in _bond(-half,half,2*ceil(half/.43),False):
            upper = lambda u: peak-slope*abs(u)+.055
            outline = [(a,upper(a)),(b,upper(b))] + [
                (u, upper(u)-.15-(.065*sin(pi*j/6) if scalloped else 0))
                for j in range(6,-1,-1) for u in [a+(b-a)*j/6]]
            self.mesh('verge',oriented_profile(outline,.055,'x',0,-roof_end+.0275),
                      scalloped=scalloped)
        for a,b in _bond(-roof_end,roof_end,ceil(self.d/.36),False):
            self.mesh('ridge',oriented_profile([(-.13,peak-.13*slope-.045),(.13,peak-.13*slope-.045),(0,self.h)],
                                              b-a,'x',0,(a+b)/2))
        return self.document(dict(frame_count=len(stations), entrance_width=DOOR))


def build_document(request):
    return Zaanse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, _, stations = Zaanse(document.request).layout()
    for role, count in (('post',2),('tie',1)):
        frames = sorted(p.parameters['frame'] for p in document.placements if p.role == role)
        yield (f'zaanse_{role}_frames', frames == [i for i in range(len(stations)) for _ in range(count)],
               'Every frame station has its timbers.', 'Frame timber is missing or duplicated.', [])
    doors = [p for p in document.placements if p.role == 'door']
    yield ('zaanse_fixed_entrance', len(doors) == 1 and abs(doors[0].dimensions[0]-DOOR)<1e-7,
           'The street entrance has a fixed width.', 'Street entrance missing or resized.', [])
