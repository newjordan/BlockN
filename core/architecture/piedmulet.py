"""Southwestern French pied-de-mulet pigeonnier with a raised flight wall."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('piedmulet', '1.0.0', 'Pied-de-Mulet Pigeonnier Architect')
PRODUCT = STYLE = 'pied-de-mulet-pigeonnier'
SIZE = dict(width=(3.6, 6), height=(5.4, 8), depth=(4, 7))
VARIANTS = ('cream-limestone-and-ochre-tile', 'rose-sandstone-and-russet-tile')
PROFILES = ('single-flight-row', 'double-flight-row')
KINDS = dict(plinth='floor', masonry='wall', belt='wall', lintel='wall',
             landing='wall', rafter='beam', tile='roof')
FORMS = {PRODUCT: form(PRODUCT, 'A southwestern French dovecote with two offset shed roofs.',
                      (4.5, 6.5, 5.4), VARIANTS, KINDS, size=SIZE,
                      lines={'flight': PROFILES})}
WALL = .30
STEP = .99
DOOR = .92
HEAD = 1.94


class Pigeonnier(Composer):
    module = sys.modules[__name__]
    SIZE = (3.6, 8)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x = self.w/2-.22
        z = self.d/2-.22
        split = self.d * self.vary('roof-split', .20) / 12
        pitch = min(.29 * self.vary('roof-pitch', .13), (self.h-STEP-3.06)/self.d)
        return x, z, split, pitch

    def roof(self, z, upper, pitch):
        return self.h + pitch*(z-self.d/2) - (0 if upper else STEP)

    def openings(self):
        x, _, split, pitch = self.layout()
        top = self.roof(split, True, pitch)
        count = ceil((2*x-.64)/.56)
        rows = 1 + (verse(self.request)['flight'] == PROFILES[1])
        return [(row, (a+b)/2, top-.38-.29*row)
                for row in range(rows) for a,b in _bond(-x+.32, x-.32, count, False)]

    def substance(self, role, kind):
        if kind == 'roof':
            return 'terracotta'
        if kind == 'beam':
            return 'oak'
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        x,z,s,pitch = self.layout()
        warm = self.variant == VARIANTS[1]
        stone = (183,131,104,255) if warm else (218,200,164,255)
        self.PALETTE = dict(wall=stone, floor=stone, belt=(231,215,185,255),
                            beam=(108,74,47,255), tile=(146,59,43,255) if warm else (188,102,59,255))
        self.ashlar('plinth', (0,.09,0), (2*x,.18,2*z))
        self.shell('masonry', -x,x,-z,z,.18,HEAD,WALL,faces='blr')
        for a,b in [(-x,-.62),(.62,x)]:
            self.run('masonry','x',(a+b)/2,-z+WALL/2,b-a,.18,HEAD+.18,WALL)
        for a,b in [(-.62,-DOOR/2),(DOOR/2,.62)]:
            self.run('masonry','x',(a+b)/2,-z+WALL/2,b-a,.18,HEAD,WALL)
        self.member('lintel',-.62,.62,HEAD,HEAD+.18,-z,-z+WALL)
        self.shell('masonry',-x,x,-z,z,HEAD,HEAD+.18,WALL,faces='blr')
        self.shell('masonry',-x,x,-z,z,HEAD+.18,2.46,WALL)
        self.shell('belt',-x-.085,x+.085,-z-.085,z+.085,2.46,2.57,WALL+.085)
        base = 2.57

        for upper,a,b in [(False,-z,s),(True,s,z)]:
            def outline(start, stop):
                return [(start, base), (stop, base), (stop, self.roof(stop, upper, pitch)-.13),
                        (start, self.roof(start, upper, pitch)-.13)]

            a1,b1 = a+(0 if upper else WALL),b-(WALL if upper else 0)
            for side in (-1,1):
                self.profile_wall('masonry', outline(a1, b1), 'z', side*(x-WALL/2), WALL)
            end = outline(b1, b) if upper else outline(a, a1)
            self.profile_wall('masonry', end, 'z', 0, 2*x)

            def roof_member(role, l,r,a,b,drop,thickness):
                ya,yb = (self.roof(t,upper,pitch)-drop for t in (a,b))
                self.mesh(role,oriented_profile([(a,ya-thickness),(b,yb-thickness),
                                                (b,yb),(a,ya)],r-l,'z',0,(l+r)/2),
                          tier=int(upper))

            a2,b2 = (s-.07,self.d/2) if upper else (-self.d/2,s+.04)
            for l,r in _bond(-x,x,ceil(2*x/.55),False):
                roof_member('rafter',l,l+.085,a2,b2,.07,.14)
            for row,(p,q) in enumerate(_bond(a2,b2,ceil((b2-a2)/.38),False)):
                for l,r in _bond(-self.w/2,self.w/2,ceil(self.w/.24),row%2):
                    roof_member('tile',l,r,p,q,0,.071)

        # The upper flight wall faces the lower roof; small apertures are actual voids.
        top = self.roof(s,True,pitch)
        openings = self.openings()

        def flight_stone(l, r, low, high):
            self.run('masonry','x',(l+r)/2,s+WALL/2,r-l,low,high,WALL)

        course = base
        for row in sorted({row for row,_,_ in openings}, reverse=True):
            holes = [(u,y) for i,u,y in openings if i == row]
            y = holes[0][1]
            flight_stone(-x,x,course,y)
            left = -x
            for u,_ in holes:
                flight_stone(left,u-.115,y,y+.16)
                for a,b in [(u-.115,u-.07),(u+.07,u+.115)]:
                    self.member('masonry',a,b,y,y+.16,s,s+WALL)
                self.member('lintel',u-.115,u+.115,y+.16,y+.22,s,s+WALL)
                left = u+.115
            flight_stone(left,x,y,y+.16)
            left = -x
            for u,_ in holes:
                self.member('masonry',left,u-.115,y+.16,y+.22,s,s+WALL)
                left = u+.115
            self.member('masonry',left,x,y+.16,y+.22,s,s+WALL)
            course = y+.22
            for a,b in _bond(-x+.22,x-.22,ceil(2*x/.85),False):
                self.member('landing',a,b,y-.065,y,s-.16,s,row=row)
        flight_stone(-x,x,course,top-.13)
        return self.document({'flight': verse(self.request)['flight'], 'roof_step': STEP,
                              'flight_openings': len(openings)})


def substances_for(form):
    return {'limestone','sandstone','oak','terracotta'}


def build_document(request):
    return Pigeonnier(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    model = Pigeonnier(document.request)
    _,z,s,_ = model.layout()
    probes = [(0,1,-z+WALL/2,DOOR/2-.01,.80,WALL/2-.01)]
    probes += [(x,y+.08,s+WALL/2,.055,.065,WALL/2-.02) for _,x,y in model.openings()]
    blocked = [p.id for p in document.placements if any(
        all(abs(v-c) < h+w/2-1e-6 for v,c,h,w in zip(q[:3],p.position,q[3:],p.dimensions))
        for q in probes)]
    yield ('piedmulet_clear_openings', not blocked, 'Door and flight holes are clear.',
           'Door or flight hole is obstructed.', blocked)
    tiles = [p for p in document.placements if p.role == 'tile']
    tiers = [[p for p in tiles if p.parameters.get('tier') == i] for i in range(2)]
    separated = all(tiers) and min(p.position[1] for p in tiers[1]) > max(p.position[1] for p in tiers[0])
    yield ('piedmulet_stepped_roof', separated, 'The two shed roofs leave a raised flight wall.',
           'A roof tier is missing or the flight wall is not raised.', [p.id for p in tiles])
