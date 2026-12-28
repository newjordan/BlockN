"""Toraja-inspired alang: a raised rice bin under a longitudinal saddle roof."""
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('alang', '1.0.0', 'Toraja Alang Granary Architect')
PRODUCT = STYLE = 'toraja-alang-granary'
SIZE = dict(width=(3.6, 5.8), height=(5.6, 8.2), depth=(6., 10.))
PROFILES = ('low-sweep', 'high-sweep')
VARIANTS = ('dark-hardwood-and-red', 'silvered-shakes-and-ochre')
KINDS = dict(foot='foundation', post='column', bearer='beam', floor='floor',
             board='wall', jamb='beam', fascia='trim', ladder='stair',
             rafter='beam', purlin='beam', shake='roof', ridge='roof')
SUBSTANCES = {**dict.fromkeys(KINDS, 'hardwood'), 'foot': 'granite'}
FORMS = {PRODUCT: form(PRODUCT, 'Raised Toraja-inspired rice granary with a swept saddle roof.',
                       (4.6, 6.8, 8.), VARIANTS, KINDS, size=SIZE, lines={'sweep': PROFILES})}


class Alang(Composer):
    module = sys.modules[__name__]
    SIZE = (3.6, 10.)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        deep = verse(self.request)['sweep'] == PROFILES[1]
        rise = (1.58 if deep else 1.02)*self.vary('end-rise', .10)
        # A low granary keeps its storage volume even under the higher sweep.
        rise = min(rise, self.h-4.05)
        n = 2*ceil(self.d/1.28)
        zs = [-self.d/2+self.d*i/n for i in range(n+1)]
        return rise, zs

    def compose(self):
        rise, zs = self.layout()
        pale = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (91, 54, 36, 255))
        self.PALETTE.update(foot=(127, 119, 105, 255), board=(139, 82, 47, 255),
                            shake=(134, 128, 111, 255) if pale else (67, 55, 44, 255),
                            ridge=(107, 101, 86, 255) if pale else (51, 39, 32, 255),
                            fascia=(193, 137, 55, 255) if pale else (147, 50, 31, 255))
        bx, bz = self.w/2-.62, self.d/2-1.35
        sill = 1.62
        half_roof = self.w/2
        cross_rise = .44*half_roof

        def roof(x, z):
            return self.h-.075-rise*(1-(2*z/self.d)**2)-cross_rise*abs(x)/half_roof

        # Two post rows leave the shaded space underneath open. The floor
        # joists cross the bearer rows at each post frame.
        bays = ceil(2*bz/1.85)
        frames = [-bz+.15+(2*bz-.30)*i/bays for i in range(bays+1)]
        for x in (-bx+.16, bx-.16):
            for z in frames:
                self.lathe('foot', x, z, [(0,.245),(.19,.205)], sides=12)
                self.lathe('post', x, z, [(.19,.14),(1.25,.115),(1.35,.165),(1.38,.12),
                                          (1.40,.115)], sides=16)
            self.member('bearer', x-.12,x+.12,1.40,1.51,-bz-.14,bz+.14)
        for z in frames:
            self.member('bearer',-bx-.08,bx+.08,1.51,1.58,z-.08,z+.08)
        for a,b in _bond(-bx,bx,ceil(2*bx/.24),False):
            self.member('floor',a,b,1.58,sill,-bz,bz)

        # Vertical bin boards meet the roof underside; the front boards above
        # the door sit on a lintel, not across the access opening.
        def board(a, b, c, d, bottom):
            top = min(roof(x,z) for x in (a,b) for z in (c,d, max(c,min(d,0))))-.31
            self.member('board',a,b,bottom,top,c,d)

        for a,b in _bond(-bz+.06,bz-.06,ceil(2*bz/.25),False):
            for c,d in ((-bx,-bx+.065),(bx-.065,bx)):
                board(c,d,a,b,sill)
        for a,b in _bond(-bx,bx,ceil(2*bx/.24),False):
            board(a,b,bz-.065,bz,sill)
        door, lintel = .39, 2.99
        for a,b,bottom in ((-bx,-door-.075,sill),(-door-.075,door+.075,lintel+.09),
                           (door+.075,bx,sill)):
            for c,d in _bond(a,b,ceil((b-a)/.24),False):
                board(c,d,-bz,-bz+.065,bottom)
        for a,b in ((-door-.075,-door),(door,door+.075)):
            self.member('jamb',a,b,sill,lintel,-bz-.045,-bz+.09)
        self.member('jamb',-door-.075,door+.075,lintel,lintel+.09,-bz-.045,-bz+.09)

        # The ladder ends at the sill. Rails lean from the exposed apron
        # back toward the front of the bin; treads retain their own section.
        for x in (-.35,.35):
            self.mesh('ladder', hull([(xx,y,z+t) for xx in (x-.045,x+.045)
                                     for y,z in ((0,-bz-1.07),(sill,-bz+.04))
                                     for t in (-.045,.045)]))
        for i in range(1,7):
            y = sill*i/7
            z = -bz-1.07+1.11*i/7
            self.member('ladder',-.35,.35,y-.027,y+.027,z-.075,z+.075)

        # The generating curve becomes straight timber chords and fitted
        # shakes between stations. The cross-section remains a gable.
        def panel(role, a,b,c,d,yc,yd, drop, thick):
            self.mesh(role, hull([(x, y-cross_rise*abs(x)/half_roof-drop-t, z)
                                  for x in (a,b) for y,z in ((yc,c),(yd,d))
                                  for t in (0,thick)]))

        for i,(c,d) in enumerate(zip(zs,zs[1:])):
            yc,yd = roof(0,c),roof(0,d)
            for a,b in ((-half_roof,0),(0,half_roof)):
                for e,f in _bond(a,b,ceil((b-a)/.25),bool(i%2)):
                    panel('shake',e,f,c,d,yc,yd,0,.045)
                # Pitch and longitudinal curvature do not cross the ridge.
                for j in range(5):
                    x = a+(b-a)*(j+.5)/5
                    panel('purlin',x-.047,x+.047,c,d,yc,yd,.045,.095)
                if i == 0:
                    panel('fascia',a,b,c,c+.085,yc,yc+(yd-yc)*.085/(d-c),.04,.18)
                if i == len(zs)-2:
                    panel('fascia',a,b,d-.085,d,yd-(yd-yc)*.085/(d-c),yd,.04,.18)
            for a,b in ((-half_roof,-half_roof+.08),(half_roof-.08,half_roof)):
                panel('fascia',a,b,c,d,yc,yd,.04,.175)
            for a,b in ((-.095,0),(0,.095)):
                panel('ridge',a,b,c,d,yc,yd,-.075,.10)
        for z in zs:
            c = max(z-.065, zs[0])
            d = min(z+.065, zs[-1])
            for a,b in ((-half_roof,0),(0,half_roof)):
                panel('rafter',a,b,c,d,roof(0,z),roof(0,z),.14,.17)
        return self.document({'support_frames': len(frames), 'roof_stations': len(zs), 'end_rise': rise})


def substances_for(form):
    return set(SUBSTANCES.values())


def build_document(request):
    return Alang(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    granary = Alang(document.request)
    rise, zs = granary.layout()
    ridge = [p for p in document.placements if p.role == 'ridge']
    actual = sorted(tuple(round(v,6) for v in (p.position[0],p.position[2],p.dimensions[2],
                                               p.position[1]+p.dimensions[1]/2)) for p in ridge)
    expected = sorted(tuple(round(v,6) for v in (x,(a+b)/2,b-a,
        granary.h-rise*(1-(2*max(abs(a),abs(b))/granary.d)**2)))
        for a,b in zip(zs,zs[1:]) for x in (-.0475,.0475))
    yield 'continuous_swept_ridge', actual == expected, 'Ridge chords follow the saddle.', \
        'A ridge chord is missing or displaced.', [p.id for p in ridge]
    bz = granary.d/2-1.35
    blocked = [p.id for p in document.placements if all(min(c+d/2,b)-max(c-d/2,a)>1e-6
               for c,d,(a,b) in zip(p.position,p.dimensions,
                                    ((-.39,.39),(1.62,2.99),(-bz-.045,-bz+.09))))]
    yield 'clear_bin_hatch', not blocked, 'The bin hatch is open.', 'The hatch is blocked.', blocked
