"""Ushi-oni: interpretive giant puppets, hook-scarfed necks. Y up, metres."""
from math import pi, sin, cos
from . import renritsu
from .aomori_nebuta import paper, rod
from .hikone_kaidan import journal
from .kigumi import block
from .woolhall import cut_stock

SITES = [(20+11*i, 6, -41+.45*i*i) for i in range(-5,6)]
POLL = (0,9,0)


def scarf(draft=.06):
    """Returning lips above and below a central lap; alternating driven pins."""
    ys = [.4,3,3.36,3.72,3.96,5.04,5.28,5.64,6,8.6]
    for half,name in enumerate(('root','leader')):
        m = cut_stock([-.4,-.22,0,.22,.4],ys,[-.4,-.22,-.12,.12,.4],
                      lambda i,j,k:not (j in (3,5) and k==2) and (i >= (4,3,2,2,2,2,2,1,0)[j])==bool(half))
        x,y,z = m.vertices.T
        for s in (-1,1):
            mask = (abs(y-4.5-.66*s)<.13)
            z[mask & (z==.12)] += s*draft*x[mask & (z==.12)]
        yield name,m
    for s in (-1,1):
        h = 4.5+s*.66
        m = block(-.62,.62,h-.12,h+.12,-.12,.12)
        x,y,z = m.vertices.T
        z[z>0] += s*draft*x[z>0]
        yield 'drift',m


def lever():
    yield 'drum',journal(-1,1,.206,.4)
    yield 'tail',block(-.4,.4,-3,-.4,-.4,.4)
    yield 'weight',block(-1,1,-4,-3,-.85,.85)
    yield from scarf()
    yield 'spindle',journal(-1.15,1.15,.2).apply_translation(POLL)
    yield 'socket',journal(-.42,.42,.2,.4).apply_translation(POLL)
    for j in range(16):
        y = .5+j*.5
        if not 2.9<y<6:
            yield 'gold' if j%2 else 'ink',block(-.48,.48,y,y+.13,-.48,.48)


def mask(i):
    hue = ('scarlet','sea','violet')[i%3]
    yield from paper(0,0,-1.3,2.57,2.25,1.9,lambda k,j:hue if k<3 else 'ink')
    yield from paper(0,-.95,-3,1.65,.94,1,lambda k,j:'ink' if k<1 else 'rust')
    for s in (-1,1):
        x = s*.75
        yield 'hub',journal(x-.28,x+.28,.206,.4)
        yield 'cheekbone',block(x-.25,x+.25,-.28,.28,-3,-.4)
        yield 'snow',rod((x,.28,-2.7),(x,.28,-3.21),.54)
        yield 'ink',rod((x,.28,-3.21),(x,.28,-3.36),.31)
        yield 'gold',rod((0,.42,-3.31),(s*1.8,1.31,-2.76),.16)
        yield 'ink',rod((s*.64,-.77,-3.7),(s*.64,-.77,-4),.32)
        yield 'snow',rod((s*1.22,-1.35,-3.53),(s*1.5,-.49,-3.57),.14)
        yield hue,rod((s*2,0,-1.4),(s*3.6,.6,-1.1),.42)
        def horn(t):
            return s*(1.45+2.66*sin(t*pi*.61)),1+3.35*t*t,-1.55-t
        for j in range(18):
            yield 'gold' if j%4 else 'ink',rod(horn(j/18),horn((j+1)/18),.49-.024*j)
    for j in range(24):
        a,b = j*pi/12,(j+1)*pi/12
        def ring(t):
            return .6*cos(t),-1.64+.6*sin(t),-4
        yield 'gold',rod(ring(a),ring(b),.088)


def moving():
    for i,(x,h,z) in enumerate(SITES):
        for role,m in lever():
            yield role,m.apply_translation((x,h,z))
        for role,m in mask(i):
            yield role,m.apply_translation((x,h+9,z if role in ("hub","cheekbone") else z-1.25))


def members():
    yield from renritsu.members()
    yield 'street',block(-43,83,-.5,0,-56,-11)
    for i,(x,h,z) in enumerate(SITES):
        yield 'board',block(x-4,x+4,0,.6,z-4,z+10)
        yield 'axle',journal(-2,2,.2).apply_translation((x,h,z))
        for s in (-1,1):
            u = x+1.52*s
            yield 'pillow',journal(u-.36,u+.36,.2,.4).apply_translation((0,h,z))
            yield 'pier',block(u-.36,u+.36,.6,h-.4,z-.4,z+.4)
            for d in (-1,1):
                yield 'brace',rod((u,.6,z+3*d),(u,5,z),.15)
            yield 'ridge',rod((u,4,z),(u,4,z+9),.2)
            yield 'pier',block(u-.36,u+.36,.6,4,z+8,z+8.8)
            for j in range(40):
                a = z+1+j*.21
                yield 'gold' if j%5==0 else 'rust',rod((u,4,a),(x+3*s,.85+.25*cos(j),a),.103)
        yield from paper(x,4,z+5.2,3,2.6,4.2,lambda k,j:'gold' if k==1 else ('scarlet','sea','violet')[i%3])
    yield from moving()
