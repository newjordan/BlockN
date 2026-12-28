"""Basque open-air pelota courts: a striking wall, clear run and side terraces."""
from math import ceil
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('fronton', '1.0.0', 'Basque Pelota Fronton Architect')
PRODUCT = STYLE = 'basque-pelota-fronton'
SIZE = dict(width=(11., 19.), height=(6., 11.), depth=(22., 42.))
PROFILES = ('open-square', 'left-wall')
VARIANTS = ('green-limestone', 'white-sandstone')
KINDS = dict(paving='floor', play_wall='wall', return_wall='wall', pier='wall',
             coping='wall', terrace='floor', line='floor')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(paving='cast-concrete', play_wall='lime-plaster', line='lime-plaster')
FORMS = {PRODUCT: form(PRODUCT, 'Open-air pelota court with a smooth striking face and stepped seating.',
                      (14., 8., 30.), VARIANTS, KINDS.keys()-{'return_wall'}, size=SIZE, lines={'court': PROFILES})}


def substances_for(form):
    return {*SUBSTANCES.values(), DEFAULT_SUBSTANCE, 'sandstone'}


class Fronton(Composer):
    module = sys.modules[__name__]
    SIZE = (6., 42.)

    def substance(self, role, kind):
        if self.variant == VARIANTS[1] and role not in SUBSTANCES:
            return 'sandstone'
        return super().substance(role, kind)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        green = self.variant == VARIANTS[0]
        left = verse(self.request)['court'] == PROFILES[1]
        stone = (153, 149, 134, 255) if green else (182, 147, 119, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(paving=(105, 112, 110, 255), line=(240, 232, 207, 255),
                            play_wall=(46, 110, 86, 255) if green else (225, 217, 196, 255))
        x0, x1, z0, z1 = -w/2, w/2, -d/2, d/2
        face, floor = z0+1.18, .16
        edge = x1-2.72
        inner = x0+.46 if left else x0+.10
        spacing = 3.35*self.vary('pier-spacing', .10)

        def runs(a, b, limit):
            return _bond(a, b, ceil((b-a)/limit), False)

        for a,b in runs(x0,x1,2.2):
            for c,e in runs(z0,z1,2.2):
                self.member('paving',a,b,0,floor,c,e)
        # Backing and piers carry a continuously rendered face; the render is laid in lifts.
        self.ashlar('pier',((x0+edge)/2,(h-.16+floor)/2,face-.38),
                    (edge-x0,h-.16-floor,.67),axis='x')
        wall_bays = runs(x0,edge,spacing)
        for i,(a,b) in enumerate(wall_bays):
            cx = (a+b)/2 + (b-a)*(self.vary(f'pier-{i}', .08)-1)
            self.ashlar('pier',(cx,(floor+h*.78)/2,(z0+face-.71)/2),
                        (.58,h*.78-floor,face-.71-z0),axis='z',bay=i)
        # Coping stones have their own stock-length limit independent of pier spacing.
        for a,b in runs(x0,edge,1.50):
            self.member('coping',a,b,h-.16,h,face-.75,face+.025)
        for row,(lo,hi) in enumerate(runs(floor,h-.16,.55)):
            for a,b in runs(x0,edge,1.55):
                self.member('play_wall',a,b,lo,hi,face-.05,face,striking=True,row=row)
        self.member('line',inner,edge,floor+.82,floor+.88,face,face+.006)

        if left:
            self.ashlar('return_wall',(x0+.21,(floor+h*.61)/2,(face+z1)/2),
                        (.42,h*.61-floor,z1-face),axis='z')
            for lo,hi in runs(floor,h*.61,.55):
                for a,b in runs(face,z1,1.55):
                    self.member('play_wall',x0+.42,inner,lo,hi,a,b)
        # Two low flights at the ends give access to all four spectator tiers.
        stand0, stand1 = face+2.2, z1-1.1
        terraces = runs(stand0,stand1,2.65)
        for i in range(4):
            a = edge+i*.68
            top = floor+(i+1)*.36
            for c,e in terraces:
                self.member('terrace',a,a+.68,floor,top,c,e,tier=i)
            for c,e in ((stand0-.84,stand0),(stand1,stand1+.84)):
                self.member('terrace',a,a+.68,floor,top-.18,c,e,tier=i)
        marks = []
        z = face+4.5
        while z < z1-1.5:
            self.member('line',inner,edge,floor,floor+.006,z,z+.055)
            marks.append(z)
            z += 4.5
        return self.document(dict(face=face, floor=floor, wall_top=h-.16, wall_left=x0, court_left=inner, court_right=edge,
                                  court_end=z1, left_wall=left, pier_bays=len(wall_bays),
                                  terrace_bays=len(terraces), marks=marks))


def build_document(request):
    return Fronton(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    r = document.metadata['fronton_rules']
    floor, face, end = r['floor'], r['face'], r['court_end']
    inner, edge = r['court_left'], r['court_right']
    def bounds(p):
        return [(c-s/2,c+s/2) for c,s in zip(p.position,p.dimensions)]
    blocked = [p.id for p in document.placements if all(a < hi-1e-6 and b > lo+1e-6
               for (a,b),lo,hi in zip(bounds(p),(inner,floor+.01,face+.012),(edge,floor+2.5,end)))]
    yield ('clear_play_run', not blocked, 'Court is clear through the open baseline.',
           'A member protrudes into the playing area.', blocked)
    def covers(spans, lo, hi):
        spans = sorted(spans)
        return (bool(spans) and abs(spans[0][0]-lo) < 1e-6 and abs(spans[-1][1]-hi) < 1e-6
                and all(abs(b-c) < 1e-6 for (_,b),(c,_) in zip(spans,spans[1:])))

    lifts = {}
    for p in document.placements:
        if p.role == 'play_wall' and p.parameters.get('striking'):
            x,y,z = bounds(p)
            if abs(z[1]-face) < 1e-6:
                lifts.setdefault(p.parameters['row'], []).append((x,y,p.id))
    breaks = []
    vertical = []
    for tiles in lifts.values():
        y = tiles[0][1]
        vertical.append(y)
        if not covers([x for x,_,_ in tiles],r['wall_left'],edge) or any(
                abs(a-y[0]) > 1e-6 or abs(b-y[1]) > 1e-6 for _,(a,b),_ in tiles):
            breaks.extend(pid for _,_,pid in tiles)
    continuous = not breaks and covers(vertical,floor,r['wall_top'])
    yield ('continuous_striking_wall', continuous, 'Striking face has no gaps between lifts.',
           'Striking face is missing a panel or has a displaced panel.', breaks)
