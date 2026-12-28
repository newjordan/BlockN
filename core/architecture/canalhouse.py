"""Dutch canal house with a brick crow-stepped street gable."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('canalhouse', '1.0.0', 'Dutch Stepped-Gable Architect')
PRODUCT = STYLE = 'dutch-stepped-gable-canal-house'
SIZE = {'width': (4.4, 8.4), 'height': (9, 18), 'depth': (8, 19)}
VARIANTS = ('red-brick-and-sandstone', 'brown-brick-and-limestone')
KINDS = dict(brick='wall', head='beam', sill='trim', glass='window', sash='trim',
             gable='wall', coping='trim', joist='beam', floor='floor',
             tie='beam', rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(brick='fired-clay-brick', gable='fired-clay-brick', glass='window-glass',
                  tile='clay-roof-tile', head='sandstone', sill='sandstone', coping='sandstone')
FORMS = {PRODUCT: form(PRODUCT, 'Narrow Dutch canal house with a crow-stepped brick gable.',
                       (5.8, 12.5, 12), VARIANTS, KINDS, lines={}, size=SIZE)}


class CanalHouse(Composer):
    module = sys.modules[__name__]
    SIZE = (4.4, 19)

    def substance(self, role, kind):
        if self.variant == VARIANTS[1] and role in ('head', 'sill', 'coping'):
            return 'limestone'
        return super().substance(role, kind)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        rise = self.w * .36 * self.vary('gable-rise', .12)
        eave = self.h - rise
        levels = max(2, round(eave / 2.95))
        bays = math.ceil(self.w / 2.15)
        frames = math.ceil((self.d - .66) / .72)
        return eave, levels, bays, frames

    def compose(self):
        eave, levels, bays, frames = self.layout()
        x, z = self.w / 2, self.d / 2
        red = self.variant == VARIANTS[0]
        self.PALETTE = dict(wall=(147, 75, 54, 255) if red else (99, 69, 59, 255),
                            trim=(212, 190, 152, 255) if red else (213, 207, 181, 255),
                            head=(212, 190, 152, 255) if red else (213, 207, 181, 255),
                            glass=(58, 79, 87, 255), sash=(221, 218, 192, 255),
                            tile=(158, 71, 49, 255) if red else (66, 68, 73, 255),
                            beam=(101, 69, 48, 255), floor=(140, 103, 70, 255))

        def courses(a, b, low, high, c, d, axis='x', role='brick'):
            rows = math.ceil((high-low)/.19)
            for row in range(rows):
                y0 = low+(high-low)*row/rows
                y1 = low+(high-low)*(row+1)/rows
                for l, r in _bond(a, b, math.ceil((b-a)/.37), row % 2):
                    corners = (l,r,y0,y1,c,d) if axis == 'x' else (c,d,y0,y1,l,r)
                    self.member(role, *corners)

        for face in (-1, 1):
            c, d = (-z, -z+.32) if face < 0 else (z-.32, z)
            outside = face*z
            inside = outside-face*.22
            for level in range(levels):
                base, top = (eave*k/levels for k in (level, level+1))
                for bay in range(bays):
                    a, b = (-x+self.w*k/bays for k in (bay, bay+1))
                    center = (a+b)/2
                    door = level == 0 and bay == 0
                    half = .48 if door else .49
                    l, r = center-half, center+half
                    low = 0 if door else base+.65
                    high = base+min(2.16, top-base-.25)
                    courses(a,l,base,high,c,d)
                    courses(r,b,base,high,c,d)
                    for u, v in ((a,l-.09),(r+.09,b)):
                        courses(u,v,high,high+.15,c,d)
                    self.member('head',l-.09,r+.09,high,high+.15,c,d)
                    courses(a,b,high+.15,top,c,d)
                    if door:
                        continue
                    courses(l,r,base,low-.10,c,d)
                    self.member('sill',l,r,low-.10,low,c,d)
                    self.member('glass',l,r,low,high,inside-.015,inside+.015)
                    sash_z = inside+face*.023
                    self.member('sash',center-.024,center+.024,low,high,sash_z-.012,sash_z+.012)
                    self.member('sash',l,r,low+(high-low)*.56,low+(high-low)*.56+.05,
                                sash_z-.012,sash_z+.012)

            # Nested brick bands leave one capped ledge on each side of every step.
            steps = math.ceil(x/.48)
            for step in range(steps):
                span = x*(1-step/steps)
                next_span = x*(1-(step+1)/steps)
                low = eave+(self.h-eave)*step/steps
                high = eave+(self.h-eave)*(step+1)/steps
                courses(-span,span,low,high-.085,c,d,role='gable')
                for l,r in ((-span,-next_span),(next_span,span)) if next_span else ((-span,span),):
                    self.member('coping',l,r,high-.085,high,c,d,face=face,step=step)
                if next_span:
                    courses(-next_span,next_span,high-.085,high,c,d,role='gable')

        for a,b in ((-x,-x+.32),(x-.32,x)):
            courses(-z+.32,z-.32,0,eave,a,b,'z')
        for level in range(1,levels):
            y = eave*level/levels
            n = math.ceil((self.d-.64)/.5)
            for i in range(n):
                a,b = (-z+.32+(self.d-.64)*k/n for k in (i,i+1))
                mid = (a+b)/2
                self.member('joist',-x+.22,x-.22,y-.22,y-.04,mid-.05,mid+.05)
                self.member('floor',-x+.32,x-.32,y-.04,y,a,b)

        # The ridge sits one step below the coping; rafters bear on the side walls.
        ridge = self.h-(self.h-eave)/math.ceil(x/.48)-.025
        def roof(u):
            return ridge-(ridge-eave)*abs(u)/x

        def slope(a,b,lower,upper):
            return [(a,roof(a)-lower),(b,roof(b)-lower),(b,roof(b)-upper),(a,roof(a)-upper)]

        for frame in range(frames):
            cz = -z+.33+(self.d-.66)*(frame+.5)/frames
            self.member('tie',-x,x,eave-.26,eave-.11,cz-.06,cz+.06,frame=frame)
            for side in (-1,1):
                a,b = (-x,0) if side < 0 else (0,x)
                self.mesh('rafter',oriented_profile(slope(a,b,.21,.065),.10,'x',0,cz),frame=frame,side=side)
        columns = math.ceil((self.d-.64)/.30)
        courses_per_slope = math.ceil(x/.40)
        for side in (-1,1):
            start = -x if side < 0 else 0
            for row in range(courses_per_slope):
                a,b = (start+x*k/courses_per_slope for k in (row,row+1))
                for l,r in _bond(-z+.32,z-.32,columns,row % 2):
                    self.mesh('tile',oriented_profile(slope(a,b,.065,0),r-l,'x',0,(l+r)/2))
        return self.document({'storeys': levels, 'facade_bays': bays, 'roof_frames': frames})


def build_document(request):
    return CanalHouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = CanalHouse(document.request)
    _, _, bays, frames = house.layout()
    expected = Counter((role,i,side) for i in range(frames)
                       for role,side in (('tie',0),('rafter',-1),('rafter',1)))
    observed = Counter((p.role,p.parameters.get('frame'),p.parameters.get('side',0))
                       for p in document.placements if p.role in ('tie','rafter'))
    yield ('paired_roof_frames', expected == observed, 'Paired rafters and ties repeat down the lot.',
           'Missing or duplicate roof frame member.', [])
    center = -house.w/2+house.w/(2*bays)
    z = house.d/2
    blocked = [p.id for p in document.placements
               if abs(p.position[0]-center) < .48+p.dimensions[0]/2-1e-6
               and p.position[1]-p.dimensions[1]/2 < 2-1e-6
               and abs(p.position[2])+p.dimensions[2]/2 > z-.32+1e-6]
    yield ('clear_doorways', not blocked, 'Street and rear doorways are open.',
           'A member obstructs a doorway.', blocked)
