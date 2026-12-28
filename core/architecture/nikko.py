"""Imagined Nikkō scripture gate: paired revolving libraries, metres Y up."""
from math import pi, tan
import trimesh
from . import kondo, taiyuin, yomeimon
from .garan import gallery, place
from .kigumi import block
from .matsuyama import lift
from .timberwright import through_bent
from .yumedono import drum


def round_stock(radius, lo, hi, bore=None):
    args = (hi-lo,)
    m = (trimesh.creation.annulus(bore,radius,*args) if bore else
         trimesh.creation.cylinder(radius,*args))
    m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    return m.apply_translation([0,(hi+lo)/2,0])


def shoe():
    """A loose oak cross key carries both pendant cheeks on the spindle."""
    yield 'journal',round_stock(.215,.12,.56)
    def pair(span,foot,head):
        return through_bent(span,0,foot,head,.74,post_width=.34,depth=.34,
                            rise=.16,tongue=.14)[:2]
    _,stub = pair(.8,.56,1.03)
    yield 'stub',stub.apply_translation([-.63,0,0])
    for cheek in pair(.51,.62,1.12):
        yield 'pendant',cheek
    yield 'crosskey',block(-.66,.66,.74,.9,-.07,.07)


def carousel():
    yield from shoe()
    yield 'wheel',drum(1.39,1.12,1.34)
    yield 'wheel',drum(1.39,6.34,6.56)
    yield 'axle',round_stock(.23,6.56,8.78)
    for i in range(8):
        turn = trimesh.transformations.rotation_matrix(i*pi/4,[0,1,0])
        def panel(role,a,b,c,d):
            m = block(-1,1,a,b,c,d)
            m.vertices[:,0] *= -m.vertices[:,2]*tan(pi/8)
            yield role,m.apply_transform(turn)
        yield from panel('lacquer',1.34,6.34,-1.04,-.94)
        for j in range(6):
            y = 1.34+j*.63
            yield from panel('scrollShelf',y,y+.08,-1.37,-1.04)
            for k in range(-3,4):
                x = k*.12
                for role,w,a,b,c,d in [('folio',.054,y+.08,y+.55,-1.33,-1.05),
                                       ('title',.026,y+.24,y+.51,-1.35,-1.33)]:
                    yield role,block(x-w,x+w,a,b,c,d).apply_transform(turn)
        yield from panel('scrollShelf',5.12,5.2,-1.37,-1.04)
        for role,m in yomeimon.chrysanthemum(0,5.77,-1.04):
            yield role,m.apply_transform(turn)


def portals(angle):
    yield 'transom',block(-7.5,7.5,8.8,9.2,-.46,.46)
    for side in (-1,1):
        x = side*2.7
        yield "standard",block(side*7-.28,side*7+.28,0,8.8,-.28,.28)
        yield 'thrust',round_stock(.67,0,.12).apply_translation([x,0,0])
        for lo,hi,r in ((.12,.51,.22),(8.38,8.8,.235)):
            yield 'socket',round_stock(.41,lo,hi,r).apply_translation([x,0,0])
        turn = trimesh.transformations.rotation_matrix(side*angle,[0,1,0])
        for role,m in carousel():
            yield role,m.apply_transform(turn).apply_translation([x,0,0])


def members(angle=pi/12):
    for i,(a,b) in enumerate(((-52,-14),(-14,30),(30,73))):
        y = 8*i
        yield 'court',block(-28,28,-2,y,a,b)
        if i<2:
            yield from place(taiyuin.ascent(y),0,b-16)
        for x in (-25,25):
            for z in range(a+3,b,6):
                yield from lift(taiyuin.reliquary(),x,y,z)
    for x in (-15,15):
        yield from place(taiyuin.guardian(),x,-39)
    for x in (-26,10):
        yield from lift(gallery(0,16),x,8)
    yield from lift(yomeimon.gate(),0,8)
    yield from lift(portals(angle),0,8)
    yield from lift(kondo.members(),0,16,51)
