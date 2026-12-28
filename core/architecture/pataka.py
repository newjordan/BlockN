"""Pātaka-inspired raised storehouse with a deep, ornamented front gable."""
from collections import Counter
from math import ceil
import sys

from .historic import oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, form, roll

ARCHITECT = ArchitectInfo('pataka', '1.0.0', 'Māori Pātaka Storehouse Architect')
PRODUCT = STYLE = 'maori-raised-pataka'
VARIANTS = ('kokowai-and-golden-reed', 'weathered-timber-and-grey-reed')
PORCHES = ('open-porch', 'side-screened-porch')
SIZE = dict(width=(3., 6.), height=(4., 7.), depth=(4., 8.))
KINDS = dict(post='post', bearer='beam', joist='beam', deck='floor', stud='post',
             plank='wall', door='door', door_batten='beam', lintel='beam', rafter='beam', purlin='beam',
             bundle='roof', bargeboard='roof', relief='ornament', ladder='stair', screen='wall')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = {'bundle': 'thatch'}
DOOR = (.82, 1.22)
FORMS = {PRODUCT: form(PRODUCT, 'Raised timber storehouse with a deep sheltering front gable.',
                       (4.5, 5.4, 6.), VARIANTS, KINDS.keys()-{'screen'}, size=SIZE,
                       lines={'porch': PORCHES})}


def spans(a, b, pitch):
    n = ceil((b-a)/pitch)
    return [(a+(b-a)*i/n, a+(b-a)*(i+1)/n) for i in range(n)]


class Pataka(Poem):
    module = sys.modules[__name__]
    SIZE = (3., 8.)

    def layout(self):
        x = self.w/2-.31
        front = -self.d/2+1.43
        back = self.d/2-.25
        deck = 1.08*self.vary('deck-datum', .12)
        rise = (.29*self.h)*self.vary('gable-rise', .10)
        return x, front, back, deck, rise

    def compose(self):
        x, front, back, deck, rise = self.layout()
        w, h, d = self.w, self.h, self.d
        porch = front-.91
        spring = h-rise
        wall = spring-.16
        half, door_h = DOOR[0]/2, DOOR[1]
        red = self.variant == VARIANTS[0]
        trim = (144, 51, 35, 255) if red else (112, 102, 83, 255)
        reed = (157, 126, 72) if red else (119, 115, 100)
        self.PALETTE = dict.fromkeys(KINDS, (119, 81, 48, 255) if red else (133, 129, 112, 255))
        self.PALETTE.update(bargeboard=trim, stud=trim, lintel=trim, door=trim,
                            relief=(204, 151, 96, 255) if red else (166, 152, 119, 255))
        frame = spans(porch+.08, back-.08, 1.27)
        stations = [frame[0][0], *(b for _, b in frame)]
        for i, z in enumerate(stations):
            for side in (-1, 1):
                u = side*(x-.15)
                self.member('post', u-.11, u+.11, 0, deck-.29, z-.10, z+.10, station=i, side=side)
            self.member('joist', -x, x, deck-.16, deck-.045, z-.065, z+.065, station=i)
        for a, b in spans(porch, back, 1.9):
            for side in (-1, 1):
                u = side*(x-.15)
                self.member('bearer', u-.085, u+.085, deck-.29, deck-.16, a, b)
        for a, b in spans(porch, back, .19):
            for l, r in spans(-x, x, 2.8):
                self.member('deck', l, r, deck-.045, deck, a, b)
        for side in (-1, 1):
            u = side*(x-.05)
            for a, b in spans(front, back, .23):
                self.member('plank', u-.043, u+.043, deck, wall, a, b-.003, face='side')
            for z in stations:
                if front < z < back:
                    self.member('stud', u-.065, u+.065, deck, wall, z-.055, z+.055)
            for z in (porch+.08, front, back-.07):
                self.member('stud', u-.073, u+.073, deck, wall, z-.056, z+.056)
            if self.line('porch') == PORCHES[1]:
                for a, b in spans(porch+.05, front-.05, .14):
                    self.member('screen', u-.03, u+.03, deck, deck+.81, a, b-.037, side=side)
        for face, z in [('front', front), ('back', back-.045)]:
            runs = [(-x, -half, deck), (half, x, deck), (-half, half, deck+door_h)] if face == 'front' else [(-x, x, deck)]
            for l, r, bottom in runs:
                for a, b in spans(l, r, .22):
                    self.member('plank', a, b-.003, bottom, wall, z-.041, z+.041, face=face)
            for a, b in spans(-x, x, .21):
                crown = min(h-rise*abs(c)/(w/2) for c in (a,b))-.105
                self.member('plank', a, b-.003, wall, crown, z-.041,z+.041, face='gable')
        self.member('lintel', -half-.14, half+.14, deck+door_h, deck+door_h+.11, front-.093, front+.055)
        self.member('door_batten', -half+.015, half-.015, deck, deck+.11, front+.058, front+.11)
        self.member('door_batten', -half+.015, half-.015, deck+door_h-.19, deck+door_h-.10, front+.058, front+.11)
        for a,b in spans(-half+.015, half-.015, .22):
            self.member('door', a,b-.003, deck+.02,deck+door_h-.02,front+.028,front+.083)

        def slope(role, a, b, za, zb, drop, thick, **tags):
            ya, yb = (h-rise*abs(c)/(w/2)-drop for c in (a,b))
            pts = [(a,ya-thick), (b,yb-thick), (b,yb), (a,ya)]
            self.mesh(role, oriented_profile(pts, zb-za, 'x', 0, (za+zb)/2), **tags)

        for side in (-1, 1):
            l, r = sorted((0, side*w/2))
            for i,z in enumerate(stations):
                slope('rafter', l, r, z-.047,z+.047,.14,.12, side=side, station=i)
            for a,b in spans(l,r,.50):
                for za,zb in spans(-d/2+.09,d/2-.09,2.):
                    slope('purlin', a,a+.064,za,zb,.071,.07)
            courses = spans(l,r,.32)
            for i,(a,b) in enumerate(courses):
                for j,(za,zb) in enumerate(spans(-d/2,d/2,.43)):
                    tone = self.pick(f'reed:{side}:{i}:{j}', (-9,-4,0,5,10))
                    self.PALETTE['bundle'] = tuple(c+tone for c in reed)+(255,)
                    slope('bundle', a,b,za,zb if zb == d/2 else zb-.004,0,.072,side=side,course=i,strip=j)
            slope('bargeboard', l,r,-d/2,-d/2+.075,.071,.234,side=side)
            # Shallow geometric facets, not a reproduction of customary carving.
            for a,b in spans(l+.042,r-.042,.25):
                u = (a+b)/2
                y = h-rise*abs(u)/(w/2)-.184
                pts = [(a+.03,y),(u,y-.055),(b-.03,y),(u,y+.055)]
                self.mesh('relief', oriented_profile(pts,.016,'x',0,-d/2+.008),side=side)
        # A notched log approach reaches the deck, leaving the storage door recessed.
        for i in range(5):
            a = -d/2+(porch+d/2)*i/5
            b = -d/2+(porch+d/2)*(i+1)/5
            self.member('ladder', -.24,.24,deck*i/5,deck*(i+1)/5,a,b,step=i)
        return self.document({'porch': self.line('porch'), 'platform_height': deck,
                              'door_width': DOOR[0], 'door_height': door_h, 'support_bays': len(frame)})


def build_document(request):
    return Pataka(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = Pataka(document.request)
    _, front, back, deck, _ = house.layout()
    expected = ceil((back-front+.75)/1.27)+1
    for role in ('post','rafter'):
        items = Counter((p.parameters.get('station'), p.parameters.get('side'))
                        for p in document.placements if p.role == role)
        yield (f'paired_{role}_stations', items == Counter((i,s) for i in range(expected) for s in (-1,1)),
               'Every frame station is paired.', 'A frame station is incomplete or duplicated.', [])
    blocked = [p.id for p in document.placements if p.role == 'plank' and p.parameters['face'] == 'front'
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR[0]/2-1e-8
               and p.position[1]-p.dimensions[1]/2 < deck+DOOR[1]-1e-8]
    yield ('clear_door_frame', not blocked, 'Wall boards stop at the door.',
           'Wall boards intrude into the door aperture.', blocked)
