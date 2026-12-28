"""Greek-inspired stoa: a repeated colonnade facing a public walk."""
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('stoa', '1.0.0', 'Greek Market Stoa Architect')
PRODUCT = STYLE = 'greek-market-stoa'
SIZE = dict(width=(9., 26.), height=(4.6, 7.), depth=(4.2, 7.2))
PROFILES = ('close-bays', 'wide-bays')
VARIANTS = ('honey-limestone-and-red-clay', 'pale-marble-and-ochre-clay')
KINDS = dict(platform='floor', wall='wall', drum='column', capital='column',
             lintel='beam', tie='beam', rafter='beam',
             purlin='beam', tile='roof', ridge='roof')
SUBSTANCES = dict.fromkeys(('tie', 'rafter', 'purlin'), 'oak')
SUBSTANCES.update(tile='terracotta', ridge='terracotta')
FORMS = {PRODUCT: form(PRODUCT, 'Open Greek market walk with a stone colonnade and tiled gable.',
                       (17, 5.7, 5.8), VARIANTS, KINDS, size=SIZE, lines={'spacing': PROFILES})}
DECK = .32


class Stoa(Composer):
    module = sys.modules[__name__]
    SIZE = (4.2, 26.)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        end, front, rear = self.w/2-.58, -self.d/2+.56, self.d/2-.55
        module = 2.45 if verse(self.request)['spacing'] == PROFILES[0] else 3.0
        n = ceil(2*end/(module*self.vary('bay-module', .06)))
        marks = [-end + 2*end*i/n for i in range(n+1)]
        pitch = .31*self.vary('roof-pitch', .10)
        head = self.h-.10-pitch*max(abs(front), abs(rear))-.53
        return marks, front, rear, pitch, head

    def substance(self, role, kind):
        stone = 'marble' if self.variant == VARIANTS[1] and role in ('drum', 'capital', 'lintel') else 'limestone'
        return SUBSTANCES.get(role, stone)

    def compose(self):
        marks, front, rear, pitch, head = self.layout()
        pale = self.variant == VARIANTS[1]
        stone = (223, 214, 194, 255) if pale else (188, 158, 113, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(dict.fromkeys(('tie', 'rafter', 'purlin'), (108, 77, 50, 255)))
        self.PALETTE.update(tile=(173, 122, 66, 255) if pale else (154, 66, 45, 255),
                            ridge=(187, 135, 78, 255) if pale else (178, 81, 52, 255))
        end = marks[-1]
        self.slab('platform', -self.w/2, self.w/2, -self.d/2, self.d/2, 0, DECK/2)
        self.slab('platform', -self.w/2+.14, self.w/2-.14,
                  -self.d/2+.22, self.d/2-.12, DECK/2, DECK)
        self.ashlar('wall', (0, (DECK+head+.20)/2, rear),
                    (2*end+.32, head+.20-DECK, .36), axis='x')
        for x in (-end, end):
            z0, z1 = front+.44, rear-.18
            self.ashlar('wall', (x, (DECK+head+.20)/2, (z0+z1)/2),
                        (.32, head+.20-DECK, z1-z0), axis='z')

        def roof(z):
            return self.h-.10-pitch*abs(z)

        def slope(role, a, b, c, d, drop, thick):
            self.mesh(role, hull([(x, roof(z)-drop-t, z) for x in (a,b)
                                  for z in (c,d) for t in (0,thick)]))

        for i, x in enumerate(marks):
            # Doric-inspired tapered drums carry a flared echinus and square abacus.
            self.lathe('drum', x, front, [(DECK,.255), (head-.23,.191)], sides=24, bay=i)
            self.lathe('capital', x, front, [(head-.23,.191),(head-.08,.275)], sides=24, bay=i)
            self.member('capital', x-.29,x+.29,head-.08,head,front-.29,front+.29, bay=i)
            self.member('tie', x-.09,x+.09,head+.20,head+.32,front-.20,rear+.20, bay=i)
            for c,d in ((-self.d/2,0),(0,self.d/2)):
                slope('rafter', x-.09,x+.09,c,d,.135,.18)
        for a,b in zip(marks, marks[1:]):
            self.member('lintel', a,b,head,head+.20,front-.21,front+.21)
        # Eaves cantilever a short distance past the end frames. Clay courses
        # break at purlin lines; longitudinal tile joints alternate by course.
        xs = [-self.w/2, *marks, self.w/2]
        purlin_ends = [xs[0], *marks[1:-1], xs[-1]]
        for a,b in zip(purlin_ends,purlin_ends[1:]):
            for c,d in ((-.05,0),(0,.05)):
                slope('purlin',a,b,c,d,.055,.08)
        for sign in (-1,1):
            count = ceil(self.d/2/.45)
            zs = [sign*self.d*i/(2*count) for i in range(count+1)]
            for z in zs[1:]:
                c,d = sorted((z,z-sign*.065))
                for a,b in zip(purlin_ends,purlin_ends[1:]):
                    slope('purlin',a,b,c,d,.055,.08)
            for i,(c,d) in enumerate(zip(zs,zs[1:])):
                for a,b in _bond(-self.w/2,self.w/2,ceil(self.w/.47),bool(i%2)):
                    slope('tile',a,b,*sorted((c,d)),0,.055)
        for a,b in zip(xs,xs[1:]):
            for c,d in _bond(a,b,ceil((b-a)/.46),False):
                self.mesh('ridge', hull([(x,y,z) for x in (c,d) for y,z in
                                         ((self.h-.10-pitch*.13,-.13),(self.h,0),
                                          (self.h-.10-pitch*.13,.13),(self.h-.10,0))]))
        return self.document({'column_count': len(marks), 'roof_pitch': pitch})


def substances_for(form):
    return {'limestone', 'marble', 'oak', 'terracotta'}


def build_document(request):
    return Stoa(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    marks, front, rear, _, head = Stoa(document.request).layout()
    lintels = [p for p in document.placements if p.role == 'lintel']
    actual = sorted(tuple(round(v,6) for v in (*p.position,*p.dimensions)) for p in lintels)
    expected = sorted(tuple(round(v,6) for v in ((a+b)/2,head+.10,front,b-a,.20,.42))
                      for a,b in zip(marks,marks[1:]))
    yield 'continuous_colonnade_lintels', actual == expected, 'Lintels meet over the columns.', \
        'A lintel is missing, duplicated or displaced.', [p.id for p in lintels]
    blocked = [p.id for p in document.placements if all(min(c+d/2,b)-max(c-d/2,a)>1e-6
               for c,d,(a,b) in zip(p.position,p.dimensions,
                                    ((marks[0]+.29, marks[-1]-.29),(DECK,head),(front+.30,rear-.19))))]
    yield 'clear_market_walk', not blocked, 'The public walk is open.', 'A member obstructs the walk.', blocked
