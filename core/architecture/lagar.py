"""An Asturian cider press shed organized around a traditional beam press."""
from math import ceil, cos, sin, tau
import sys

from .historic import Composer, hull, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('lagar', '1.0.0', 'Asturian Beam-Press Lagar Architect')
PRODUCT = STYLE = 'asturian-beam-press-lagar'
SIZE = dict(width=(8, 16), height=(4.6, 7), depth=(5.5, 8.5))
VARIANTS = ('honey-stone-and-red-clay', 'grey-stone-and-aged-clay')
PROFILES = ('screw-left', 'screw-right')
KINDS = dict(paving='floor', masonry='wall', post='column', plate='beam', brace='beam',
             tie='beam', rafter='beam', tile='roof', pivot='column', lever='beam',
             screw='beam', weight='wall', bed='floor', cage='wall')
SUBSTANCES = dict.fromkeys(('post', 'plate', 'brace', 'tie', 'rafter', 'pivot',
                           'lever', 'screw', 'cage'), 'oak') | {'tile': 'terracotta'}
FORMS = {PRODUCT: form(PRODUCT, 'Open-front cider shed with a timber lever and weighted screw.',
                      (10, 5.4, 6.5), VARIANTS, KINDS, size=SIZE,
                      lines={'press': PROFILES})}
FLOOR = .18


class Lagar(Composer):
    module = sys.modules[__name__]
    SIZE = (4.6, 16)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x, z = self.w/2-.32, self.d/2-.35
        rise = min(.43*self.vary('roof-pitch', .12)*(self.d/2), self.h-3.25)
        bays = ceil(2*x/(2.65*self.vary('bent-spacing', .11)))
        marks = [-x+2*x*i/bays for i in range(bays+1)]
        hand = -1 if verse(self.request)['press'] == PROFILES[0] else 1
        return x, z, rise, marks, hand

    def compose(self):
        x, z, rise, marks, hand = self.layout()
        cool = self.variant == VARIANTS[1]
        stone = (155,158,151,255) if cool else (198,176,139,255)
        wood = (91,69,53,255) if cool else (117,77,48,255)
        self.PALETTE = dict.fromkeys(KINDS, stone) | dict.fromkeys(SUBSTANCES, wood)
        self.PALETTE['tile'] = (124,77,60,255) if cool else (174,83,49,255)
        self.slab('paving', -self.w/2,self.w/2,-self.d/2,self.d/2,0,FLOOR,module=.85)

        def roof(v):
            return self.h-rise*abs(v)/(self.d/2)

        end = z - .36
        gable = [(-end, FLOOR), (end, FLOOR), (end, roof(end)-.18),
                 (0, roof(0)-.18), (-end, roof(-end)-.18)]
        for face, at in (('left', -x+.18), ('right', x-.18)):
            self.profile_wall('masonry', gable, 'z', at, .36, face=face)
        back_wall = [(end, FLOOR), (z, FLOOR), (z, roof(z)-.18), (end, roof(end)-.18)]
        self.profile_wall('masonry', back_wall, 'z', 0, 2*x, face='back')
        front, back = -z+.12, z-.36
        plate = roof(front)-.21
        for i, u in enumerate(marks):
            self.member('post',u-.10,u+.10,FLOOR,plate-.20,front-.10,front+.10,bent=i)
            self.member('tie',u-.10,u+.10,plate-.20,plate,front+.10,back,bent=i)
        for i,(a,b) in enumerate(zip(marks,marks[1:])):
            self.member('plate',a,b,plate-.20,plate,front-.10,front+.10,bay=i)
            for u,s in ((a,1),(b,-1)):
                self.mesh('brace', hull([(u+s*q,plate-r,v)
                    for q,r in ((.10,.77),(.10,.60),(.52,.20),(.69,.20))
                    for v in (front-.07,front+.07)]), bay=i)

        for side in (-1,1):
            eave = side*self.d/2
            self.roof_plane('tile',[(-self.w/2,roof(eave),eave),(self.w/2,roof(eave),eave),
                                    (self.w/2,self.h,0),(-self.w/2,self.h,0)],
                            course=.34,piece=.26,rafter='rafter',spacing=.60)

        # Pivot, pressing bed and screw sit on the same line; only handedness changes.
        def press(role, a, b, bottom, top, near, far, **params):
            self.member(role, min(hand*a,hand*b),max(hand*a,hand*b),bottom,top,near,far,**params)

        for near,far in ((.26,.49),(.91,1.14)):
            press('pivot',-2.72,-2.47,FLOOR,2.25,near,far)
        press('pivot',-2.82,-2.37,2.25,2.47,.26,1.14)
        press('lever',-2.69,2.65,1.81,2.16,.52,.88)
        press('pivot',-2.675,-2.515,1.92,2.08,.35,1.05)  # transverse axle
        press('bed',-1.73,-.43,FLOOR,.57,.06,1.34)
        for i in range(20):
            self.mesh('cage',sector_mesh(-1.08*hand,.70,.43,.49,tau*i/20,tau*(i+.94)/20,.57,1.31))
        press('lever',-1.44,-.72,1.30,1.81,.39,1.01,press_head=True)
        press('weight',1.97,2.83,.29,.73,.30,1.10)
        self.mesh('screw', hull([(2.40*hand+.10*cos(tau*i/24), y, .70+.10*sin(tau*i/24))
                                 for i in range(24) for y in (.57, 2.58)]))
        press('screw',2.32,2.48,2.41,2.51,.15,1.25)
        return self.document(dict(bays=len(marks)-1, press=verse(self.request)['press'], roof_rise=rise))


def build_document(request):
    return Lagar(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'oak', 'terracotta'}


def rule_checks(document, form):
    model = Lagar(document.request)
    _, z, _, marks, hand = model.layout()
    parts = document.placements
    # The entire front working lane stays open, except for the post line.
    blocked = [p.id for p in parts if all(
        min(c+d/2, hi)-max(c-d/2, lo) > 1e-6
        for c,d,(lo,hi) in zip(p.position,p.dimensions,
            ((marks[0]+.4, marks[-1]-.4),(FLOOR,FLOOR+2),(-z+.24,-.64))))]
    yield ('lagar_clear_working_lane', not blocked, 'The front working lane is clear.',
           'A member obstructs the front working lane.', blocked)
    axes = {'weight': 2.40, 'screw': 2.40, 'bed': -1.08, 'cage': -1.08, 'pivot': -2.595}
    aligned = all((group := [p for p in parts if p.role == role]) and
                  abs(sum(p.position[0] for p in group)/len(group)-x*hand) < .01
                  for role,x in axes.items())
    yield ('lagar_press_alignment', aligned, 'The weighted screw, basket and pivot align along the lever.',
           'A press assembly is missing or misaligned.', [])
