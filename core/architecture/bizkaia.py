"""Five-spoked Bizkaia lagar court, speculative, metres Y up.
Reuse the Gipuzkoa split die; trap it between square lips. Drawpins shown
bent to the seated bore, not a simulation of elastic assembly.
"""
from math import tau, tan
import trimesh
from .akita import rod
from .gipuzkoa import thread, LEAD
from .kigumi import block, wedged_bent
from .woolhall import cut_stock


def draw(m):
    for v in m.vertices:
        if 2.1 < abs(v[0]) < 2.5:
            v[0] *= 1-.025*max(0,1-abs(v[1])/.4)/abs(v[0])
    return m


def crosshead():
    for half in range(2):
        yield 'die',thread(half)
    xs = [1.8,2.2,2.4,2.8]
    ys = [-.9,-.6,-.4,0,.4,.6,.9]
    zs = [-1.8,-1.1,-.6,-.1,.1,.6,1.1,1.8]
    def keep(i,j,k):
        if i<3 or i>7:
            return 2<=j<=3 and 2<=k<=4 and not (i in (1,9) and k==3)
        return not (4<=i<=6 and 1<=k<=5 and (1<=j<=4 or i==5 and 2<=k<=4))
    grid = [-x for x in reversed(xs)]+[-1.1,-.6,.6,1.1]+xs
    yield 'stock',draw(cut_stock(grid,ys[:-1],zs,keep))
    yield 'lid',cut_stock(grid,ys[-2:],zs,lambda i,j,k:keep(i,5,k))
    for s in (-1,1):
        rail = cut_stock(xs,ys,[-32,-.6,-.1,.1,.6,3],
                         lambda i,j,k:not (2<=j<=3 and 1<=k<=3 or i==1 and k==2))
        yield 'cheek',draw(rail).apply_scale([s,1,1])
        pin = cut_stock(xs[1:3],[-1.1,-.4,0,.4,1.1],[-.1,.1],lambda *p:True)
        yield 'pin',draw(pin).apply_scale([s,1,1])


def drive(turns):
    if abs(turns)>1:
        raise ValueError('travel')
    rot = trimesh.transformations.rotation_matrix(-tau*turns,[0,1,0])
    for role,m in [('screw',thread()),('capstan',rod((0,1.8,0),(0,2.6,0),.48)),
                   ('bar',rod((-4,2.25,0),(4,2.25,0),.11))]:
        yield role,m.apply_transform(rot).apply_translation([0,LEAD*turns,0])
    yield 'shank',rod((0,-5+LEAD*turns,0),(0,-1.8+LEAD*turns,0),.34)
    yield 'weight',block(-1.5,1.5,-7+LEAD*turns,-5+LEAD*turns,-1.5,1.5)


def press():
    yield from crosshead()
    yield from drive(0)
    yield 'lever',block(-1.8,1.8,-.9,.9,-32,-1.8)
    yield 'pivot',rod((-4,0,-30),(4,0,-30),.38)
    for s in (-1,1):
        yield 'anchor',block(3.4*s-.6,3.4*s+.6,-8,3,-31,-29)
    for j in range(12):
        yield 'mat',block(-4,4,-7+j*.45,-6.55+j*.45,-26,-18)
    for j in range(20):
        x = j*.45-4.5
        yield 'bed',block(x,x+.45,-8,-7,-27,-17)
        yield 'platen',block(x,x+.45,-1.6,-.9,-27,-17)


def hall():
    for role,m in press():
        yield role,m.apply_translation([0,8,58])
    for z in range(18,71,4):
        yield from wedged_bent(8,z,0,14)
        yield 'king',block(-.24,.24,13.61,21,z-.22,z+.22)
        for s in (-1,1):
            x = s*8
            yield 'ishi',block(x-.7,x+.7,-1,0,z-.7,z+.7)
            yield 'brace',rod((x,10,z),(4*s,13.35,z),.24)
            yield 'principal',rod((0,21,z),(10*s,13,z),.31)
            yield 'strut',rod((0,14,z),(5*s,17,z),.21)
            if z<70:
                for h in (4,8,12):
                    yield 'red',block(x-.21,x+.21,h,h+.3,z+.2,z+3.8)
                    if h!=12:
                        yield 'plaster',block(x-.09,x+.09,h+.3,h+4,z+.2,z+3.8)
                        yield 'red',rod((x,h+.3,z+.2),(x,h+4,z+3.8),.18)
    for i in range(208):
        yield 'board',block(-9,9,-.25,0,18+i*.25,18.25+i*.25)
    for i in range(-6,7):
        x = i*1.5
        y = 21.38-.8*abs(x)
        yield 'purlin',block(x-.16,x+.16,y-.15,y+.15,16,72)
    for s in (-1,1):
        for j in range(112):
            z = 16+j*.5
            yield 'rafter',rod((0,21.67,z+.25),(10*s,13.67,z+.25),.14)
            for i in range(32):
                tile = block(i*.3125,(i+1)*.3125,21.85,21.99,z,z+.5)
                tile.vertices[:,1] -= .8*tile.vertices[:,0]
                yield ('clay','rust','ochre')[(i+3*j+j*j)%3],tile.apply_scale([s,1,1])
        for i in range(25):
            x = i*.32
            yield 'gable',block(x,x+.31,14,21-.8*(x+.32),70.3,70.5).apply_scale([s,1,1])
        for h in (4,8,12):
            yield 'red',block(0,8,h,h+.32,69.79,70.21).apply_scale([s,1,1])
            for i in range(40):
                x = i*.2
                yield 'pale',block(x,x+.08,h+.32,h+1.5,70,70.16).apply_scale([s,1,1])
            yield 'rail',block(0,8,h+1.5,h+1.62,69.92,70.24).apply_scale([s,1,1])
    # Pentagon walk enclosing the open tasting yard.
    for i in range(24):
        z = 12+i*.25
        m = block(-1,1,-.25,0,z,z+.25)
        m.vertices[:,0] *= m.vertices[:,2]*tan(tau/10)
        yield 'board',m
    for x in range(-8,9,4):
        yield 'pile',block(x-.2,x+.2,-1,-.25,13,13.4)


def members():
    for i in range(5):
        rot = trimesh.transformations.rotation_matrix(i*tau/5,[0,1,0])
        for role,m in hall():
            yield role,m.apply_transform(rot)
