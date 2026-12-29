"""Medieval Gothic cloister range with a two-centred masonry arcade."""
from collections import Counter
import math
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('cloister', '1.0.0', 'Gothic Cloister Architect')
PRODUCT = STYLE = 'gothic-cloister-walk'
SIZE = {'width': (3, 6), 'height': (4.8, 8), 'depth': (7, 32)}
VARIANTS = ('limestone-and-slate', 'sandstone-and-clay')
KINDS = dict(paving='floor', wall='wall', pier='wall', impost='wall', voussoir='wall',
             haunch='wall', plate='beam', principal='beam', purlin='beam',
             brace='beam', corbel='wall', rafter='beam', tile='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Gothic cloister range with an open pointed arcade and a timber lean-to.',
                       (4.4, 6.2, 14), VARIANTS, KINDS, lines={}, size=SIZE)}
ARC_X = .22  # arcade centre measured inward from the court-side roof edge
RING = .21
STONES = 5  # per half-arch


class Cloister(Composer):
    module = sys.modules[__name__]
    SIZE = (3, 32)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        axis = _bond(-self.d/2+.23, self.d/2-.23,
                     math.ceil((self.d-.46)/(3*self.vary('bay-spacing', .11))), False)
        # Cap the roof drop so even the broadest, lowest range can seat its arcade.
        drop = min(self.w*.38*self.vary('roof-pitch', .14), self.h-3.85)
        return axis, drop

    def arch(self, bay, drop):
        a, b = bay
        half = (b-a)/2-.24
        offset = half*.72
        radius = half+offset
        wall_top = self.h - drop - .74
        outer_rise = math.sqrt((radius+RING)**2-offset**2)
        return half, offset, radius, wall_top-outer_rise-.12, wall_top

    def substance(self, role, kind):
        warm = self.variant == VARIANTS[1]
        if kind == 'beam':
            return 'oak'
        if role == 'tile':
            return 'clay-roof-tile' if warm else 'slate'
        return 'sandstone' if warm else 'limestone'

    def compose(self):
        bays, drop = self.layout()
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (181,127,91,255) if warm else (199,187,161,255))
        self.PALETTE.update(impost=(211,169,127,255) if warm else (223,212,186,255),
                            principal=(122,78,47,255), brace=(146,94,54,255), purlin=(97,58,37,255),
                            plate=(93,62,44,255), rafter=(108,73,49,255),
                            tile=(155,74,51,255) if warm else (67,78,90,255))
        left, right = -self.w/2, self.w/2
        cx = left+ARC_X
        sill = .13

        def stonework(role, x0, x1, y0, y1, z0, z1):
            self.ashlar(role, ((x0+x1)/2, (y0+y1)/2, (z0+z1)/2), (x1-x0, y1-y0, z1-z0), axis='z')

        def roof(x):
            return self.h-drop*(right-x)/self.w

        def sloping(role, a, b, z0, z1, inset, thickness, **tags):
            ya, yb = roof(a)-inset, roof(b)-inset
            self.mesh(role, oriented_profile([(a,ya-thickness),(b,yb-thickness),(b,yb),(a,ya)],
                                             z1-z0, 'x', 0, (z0+z1)/2), **tags)

        paving_width = self.w-.12
        for i,(a,b) in enumerate(_bond(left+.06, right-.06, math.ceil(paving_width/.58), False)):
            for lo,hi in _bond(-self.d/2,self.d/2,math.ceil(self.d/.82),i%2):
                self.member('paving',a,b,0,sill,lo,hi)
        rear = right-.19
        # The corbels replace stones in one horizontal band, not applied brackets.
        bed = roof(rear-.19)-.74
        seat = bed-1.35
        for low,high in ((sill,seat-.22),(seat,bed)):
            stonework('wall',rear-.19,rear+.09,low,high,-self.d/2,self.d/2)
        for a,b in bays:
            stonework('wall',rear-.19,rear+.09,seat-.22,seat,a+.23,b-.23)
        for i,(a,b) in enumerate(bays):
            mid = (a+b)/2
            half, offset, radius, spring, top = self.arch((a,b), drop)
            for side in (-1,1):
                edge = a if side < 0 else b
                end = edge + side*.23 if (side < 0 and i == 0 or side > 0 and i == len(bays)-1) else edge
                lo,hi = sorted((end,mid+side*half))
                stonework('pier',cx-.15,cx+.15,sill,spring-.15,lo,hi)
                self.member('impost',cx-.19,cx+.19,spring-.15,spring,lo,hi)
                lo,hi = sorted((end,mid+side*(half+RING)))
                stonework('haunch',cx-.15,cx+.15,spring,top,lo,hi)

                def arc(r, j):
                    t = math.acos(offset/r)*j/STONES
                    return (side*(r*math.cos(t)-offset), spring+r*math.sin(t))

                def profile(role, points, **tags):
                    self.mesh(role, oriented_profile(points,.30,'z',mid,cx), **tags)

                for j in range(STONES):
                    outer = [arc(radius+RING,k) for k in (j,j+.5,j+1)]
                    inner = [arc(radius,k) for k in (j+1,j+.5,j)]
                    profile('voussoir', outer+inner, unit='voussoir', bay=i, side=side, stone=j)
                    profile('haunch', outer+[(outer[-1][0],top),(outer[0][0],top)])
        stations = [bays[0][0]] + [b for _,b in bays]
        # Raked plate heads and purlins have the same pitch as both rafter sets.
        runs = list(zip([-self.d/2]+stations[1:-1], stations[1:-1]+[self.d/2]))
        for a,b in runs:
            for x,bottom in ((cx,self.h-drop-.74),(rear-.05,bed)):
                lo,hi = x-.12,x+.12
                self.mesh('plate',oriented_profile([(lo,bottom),(hi,bottom),
                    (hi,roof(hi)-.59),(lo,roof(lo)-.59)],b-a,'x',0,(a+b)/2))
            count = math.ceil((rear-.05-cx)/1.45)
            for j in range(count+1):
                x = cx+(rear-.05-cx)*j/count
                sloping('purlin',x-.08,x+.08,a,b,.21,.17)
        for i,z in enumerate(stations):
            sloping('principal',cx-.12,rear+.07,z-.1,z+.1,.38,.21,bent=i)
            wall = rear-.19
            self.member('corbel',wall-.38,rear+.09,seat-.22,seat,z-.23,z+.23,bent=i)
            toe = wall-.22
            head = wall-min(1.45,self.w*.32)
            points = [(toe-.11,seat),(toe+.11,seat),
                      (head+.11,roof(head+.11)-.59),(head-.11,roof(head-.11)-.59)]
            self.mesh('brace',oriented_profile(points,.15,'x',0,z),bent=i)
        for i,(a,b) in enumerate(_bond(-self.d/2,self.d/2,math.ceil(self.d/.62),False)):
            at = (a+b)/2
            sloping('rafter',left,right,at-.048,at+.048,.06,.15,frame=i)
        for i,(a,b) in enumerate(_bond(left,right,math.ceil(self.w/.30),False)):
            for lo,hi in _bond(-self.d/2,self.d/2,math.ceil(self.d/.43),i%2):
                sloping('tile',a,b,lo,hi,0,.06)
        return self.document({'arcade_bays':len(bays), 'roof_drop':drop})


def substances_for(form):
    return {'limestone', 'sandstone', 'oak', 'slate', 'clay-roof-tile'}


def build_document(request):
    return Cloister(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    architect = Cloister(document.request)
    bays, drop = architect.layout()
    stones = [p for p in document.placements if p.role == 'voussoir']
    actual = Counter(tuple(p.parameters.get(k) for k in ('bay','side','stone')) for p in stones)
    expected = Counter((i,side,j) for i in range(len(bays)) for side in (-1,1) for j in range(STONES))
    yield ('cloister_arches', actual == expected, 'Every pointed arch has two complete halves of cut stones.',
           'An arcade stone is missing or repeated.', [p.id for p in stones])
    probes = [(0,1.25,0,.45,1.10,architect.d/2)]
    for a,b in bays:
        half, _, _, spring, _ = architect.arch((a,b),drop)
        probes.append((-architect.w/2+ARC_X, (spring+.15)/2, (a+b)/2, .20, (spring-.15)/2, half-.04))
    blocked = [p.id for p in document.placements if any(
        all(abs(v-c) < h+w/2-1e-6 for v,c,h,w in zip(p.position,q[:3],q[3:],p.dimensions))
        for q in probes)]
    yield ('cloister_clear_walk', not blocked, 'The walk and the arcade openings are clear.',
           'A member blocks the walk or an arcade opening.', blocked)


def vaulted_garth(church, center, span):
    """Five bays square, with shared formerets and a three-bay open court."""
    from .cathedral import pointed_arc
    from .ribvault import web_courses

    c = church
    terrace = c.outer*1.2 + c.w*.05
    origin = terrace + .5
    pitch = 3.
    spring = c.b + 2.55
    width = min(span*.84, 2.8)
    c.arch('cloister_portal', c.outer, c.b, center, width, 4.8, c.t, .23, math.pi/2)
    c.portal_infill(c.outer, center, width, 4.8, span/2,
                    c.b+c.h*.036+c.aisle_h*.77, math.pi/2, c.t*.8)
    # A flush stylobate abuts the existing nave terrace; leave the garth at grade.
    def pave(left, right, lo, hi):
        c.ashlar('cloister_floor', ((left+right)/2,c.b/2,center+(lo+hi)/2),
                 (right-left,c.b,hi-lo))

    pave(terrace, origin+3.35, -8.5, 8.5)
    pave(origin+11.65, origin+16, -8.5, 8.5)
    for side in (-1, 1):
        pave(origin+3.35, origin+11.65, side*6.325-2.175, side*6.325+2.175)

    def point(i,j):
        return origin+i*pitch, center+(j-2.5)*pitch

    vaulted_slype(c, center, span, origin)
    chapter_house(c, origin+16, center)
    if c.hospice:
        from .hospice import guest_gate
        guest_gate(c)
        if c.pilgrim:
            from .pilgrim import longhouse
            longhouse(c)
            if c.emmaus:
                from .emmaus import guesthouse
                guesthouse(c)
                if c.horologium:
                    from .horologium import transept
                    transept(c)
                    if c.codex:
                        from .codex import library
                        library(c)
    if c.infirmary:
        from .infirmary import ward
        ward(c)
    if c.dormitory:
        from .abbey import dormitory
        dormitory(c, origin+17.1, center-8.5)
        if c.papier:
            from .papier import papier
            papier(c)
    if c.refectory:
        from .abbey import refectory
        refectory(c, origin+7.5, center-8.5)
    arc = pointed_arc(pitch/2, 1.92, 6)
    profile = [(1+x/(pitch/2),spring+y) for x,y in arc[:7]]
    edges = set()
    for i in range(5):
        for j in range(5):
            if i not in (0,4) and j not in (0,4):
                continue
            x,z = point(i+.5,j+.5)
            for k in (0,1):
                edges.update([((i+k,j),(i+k,j+1)), ((i,j+k),(i+1,j+k))])
                c.rib('cloister_rib', [(x+u,spring+y,z+u*(2*k-1)) for u,y in arc], .09)
            for course, stone in web_courses(profile,pitch/2,z-pitch/2,z+pitch/2,.13):
                stone.apply_translation([x,0,0])
                c.mesh('cloister_web', stone, construction='ashlar stack', unit='web',
                       course=course, cell=(i,j))

    for a,b in sorted(edges):
        x,z = point(*a)
        dx,dz = b[0]-a[0],b[1]-a[1]
        c.rib('cloister_rib', [(x+dx*(u+1.5),spring+y,z+dz*(u+1.5)) for u,y in arc], .14)
    for i,j in sorted({p for edge in edges for p in edge}):
        x,z = point(i,j)
        for bottom,height,size in [(0,.25,.66),(.25,2.1,.4),(2.35,.2,.64)]:
            c.ashlar('cloister_pier',(x,c.b+bottom+height/2,z),(size,height,size))
        if i in (0,5) and j in (0,5):
            for dx,dz in [((1 if i else -1),0),(0,(1 if j else -1))]:
                for lift in range(3):
                    run = .78-lift*.16
                    offset = .2+run/2
                    c.ashlar('cloister_spur', (x+dx*offset,c.b+.4+lift*.8,z+dz*offset),
                             (run if dx else .4,.8,run if dz else .4))


def chapter_house(c, edge, center):
    """Two square fan bays opening onto the middle of the outer walk."""
    from .fanvault import fan_courses

    start = edge+.5
    crown = c.b+5.8
    radius = 1.88
    rise = .74*radius
    spring = crown-rise
    c.ashlar('cloister_floor', (edge+4.5,c.b/2,center), (9,c.b,5))
    # Outer leaf beyond the springers; return the end walls across both corners.
    c.arch('cloister_portal',edge+.25,c.b,center,2.5,4,.5,.24,math.pi/2)
    c.portal_infill(edge+.25,center,2.5,4,2.5,crown+.18,math.pi/2,.5)

    def light(x,z,width,across=False):
        def courses(offset,bottom,span,height):
            u,v = (0,offset) if across else (offset,0)
            c.ashlar('wall_spandrel',(x+u,c.b+bottom+height/2,z+v),
                     (.5,height,span) if across else (span,height,.5))

        c.window('clerestory_frame',x,c.b+1.2,z,2.4,3.8,.5,math.pi/2 if across else 0)
        courses(0,0,width,1.2)
        courses(0,5,width,.98)
        for sign in (-1,1):
            courses(sign*(width+2.4)/4,1.2,(width-2.4)/2,3.8)

    if c.great_chapter:
        from .great_chapter import council
        council(c,edge+16,center)
    else:
        light(edge+8.75,center,5,True)
    for side in (-1,1):
        z = center+side*2
        for station in (0,4,8):
            for low,high,size in [(c.b,c.b+.3,.64),(c.b+.3,spring-.24,.36),
                                  (spring-.24,spring,.64)]:
                c.ashlar('cloister_pier',(start+station,(low+high)/2,z),
                         (size,high-low,size), chapter_station=station)
        for station in (2,6):
            x = start+station
            light(x,z+side*.25,4)
            c.ashlar('cloister_pier',(x,c.b+.23,z-side*.24),(3.36,.46,.48),seat=True)

    def place(role, mesh, **tags):
        # Rotate local aisle +Z onto cathedral +X.
        mesh.apply_transform([[0,0,1,start],[0,1,0,0],[-1,0,0,center],[0,0,0,1]])
        c.mesh('cloister_rib' if role=='rib' else 'cloister_web',mesh,
               construction='ashlar stack',unit=role,course=tags.get('ring',7),
               cell=('chapter',tags['bay']),**tags)

    fan_courses(place,2,[0,4,8],4,radius,rise,6,crown,split_heel=True)
    chapter_roof(c, edge, center, crown+.18)


def chapter_roof(c, edge, center, bed):
    """Five tied couples above the fan crowns. Coordinates measured from tie top."""
    datum = bed+.42

    def timber(unit, x, y, z, dims):
        c.add('chapter_frame', (edge+x, datum+y, center+z), dims, unit=unit)

    def cut(unit, x, width, side, points):
        mesh = oriented_profile([(side*u, datum+h) for u,h in points], width,
                                'z', center, edge+x)
        c.mesh('chapter_slate' if unit=='slate' else 'chapter_frame', mesh, unit=unit)

    def soffit(u):
        return .85*(2.15-u)

    def strip(unit, x, width, side, a, b, lift, thickness):
        lo, hi = soffit(a)+lift, soffit(b)+lift
        cut(unit, x, width, side, [(a,lo),(b,hi),(b,hi+thickness),(a,lo+thickness)])

    for side in (-1,1):
        timber('plate',4.5,-.33,side*2.25,(9,.18,.32))
    peak = soffit(0)+.30
    for i in range(5):
        x = .25+2.125*i
        timber('tie',x,-.12,0,(.22,.24,4.9))
        for side in (-1,1):
            # The principal has a level seat, not a pointed toe on the tie.
            cut('principal',x,.18,side,[(.1,soffit(.1)),(2.15,0),(2.45,0),
                                         (2.45,soffit(2.45)+.30),(.1,soffit(.1)+.30)])
            cut('strut',x,.14,side,[(.1,.08),(1.15,soffit(1.15)),
                                     (1,soffit(1)),(.1,.31)])
        cut('king',x,.18,1,[(-.1,0),(.1,0),(.1,peak-.085),(0,peak),(-.1,peak-.085)])

    for side in (-1,1):
        for x in (.07,8.93):
            for j in range(12):
                a,b = j*2.09/11,(j+1)*2.09/11
                if j==11:
                    b = 2.45
                base = -.42 if j<11 else -.24
                cut("gable",x,.14,side,[(a,base),(b,base),(b,soffit(b)+.3),(a,soffit(a)+.3)])
        for row in range(9):
            a = row*.30
            seat = min(a+.015,2.35)
            strip("batten",4.5,9.4,side,seat,seat+.10,.30,.09)
            for bay in range(5):
                strip('slate',.66+1.92*bay,1.92,side,a,a+.30,.39,.055)


def slype_radius(c, span):
    """Reserve the full chamfered buttress shaft between adjacent openings."""
    return min(1.12, (span-c.w*.036)/2)


def vaulted_slype(c, center, span, origin):
    """Covered aisle-to-garth passage: parallel sleeper walls and keyed barrel rings."""
    import numpy as np
    from core.architectural_geometry import extrude_profile
    from .cathedral import pointed_arc

    start = c.outer+c.t/2
    end = origin-.16  # stop at the western formeret
    radius = slype_radius(c, span)
    spring = c.b+2.42
    for side in (-1, 1):
        for part, bottom, height, width in [('cheek', c.b, 2.22, .22),
                                           ('springer', spring-.2, .2, .26)]:
            c.ashlar('cloister_pier', ((start+end)/2, bottom+height/2,
                     center+side*(radius-width/2)), (end-start,height,width),
                     register='slype', part=part)

    outer = pointed_arc(radius,1.38,5)
    inner = pointed_arc(radius-.22,1.16,5)
    count = math.ceil((end-start)/.65)
    depth = (end-start)/count
    for ring in range(count):
        # One saddle-shaped key spans both arcs at the crown.
        for j in range(10):
            if j == 5:
                continue
            k = 6 if j == 4 else j+1
            mesh = extrude_profile(np.vstack((outer[j:k+1],inner[j:k+1][::-1])),depth)
            mesh.vertices = mesh.vertices[:,[2,1,0]]
            mesh.invert()
            mesh.apply_translation([start+(ring+.5)*depth,spring,center])
            c.mesh('cloister_rib',mesh,construction='ashlar stack',register='slype',
                   ring=ring,unit='key' if j==4 else 'voussoir')
