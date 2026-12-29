"""Awa Sensu — speculative Tokushima dance street. Metres, Y up."""
from math import pi
from .woolhall import block, cut_stock
from .mino import sleeve
from .garan import slope
from .yamagata_hana import spin, sector
from .bonsho import rod

STATIONS = [(s,z) for z in range(-40,41,20) for s in (1,-1)]
LEAVES = range(-7,8)


def lock(t=.1):
    """Broad arm shoulder bears against inner face; vertical tusk draws from outside."""
    yield 'king',cut_stock([-11.6,-10.4],[0,9,9.8,11],[-.6,-.3,.3,.6],
                           lambda i,j,k: (j,k)!=(1,1))
    arm = cut_stock([-12.6,-12,-11.6,-10.4,-8.5],[8.8,9,9.8,10],[-.5,-.3,-.15,.15,.3,.5],
                    lambda i,j,k: i==3 or j==1 and 0<k<4 and (i,k)!=(1,2))
    key = block(-12,-11.6,8.6,10.2,-.15,.15)
    for m in (arm,key):
        x,y,z = m.vertices.T
        x[x==-12] -= t*(y[x==-12]-9.4)
    yield 'arm',arm
    yield 'kusabi',key


def leaf(j):
    h = 10.07+(j+7)*.16
    eye = sleeve(.14,.184,.34,False,True)
    eye.vertices[:] = eye.vertices[:,[2,0,1]]+[-9,h,0]
    yield 'eye',eye
    yield 'rib',block(-8.66,-7,h-.07,h+.07,-.09,.09)
    for k in range(30):
        r = 2+.22*k
        role = ('gold' if k in (0,14,28,29) else 'ink' if k in (2,3,26) else
                'red' if (k-19)**2+4*j*j<21 else 'pink' if j%2 else 'silk')
        for i in (-1,0,1):
            yield from ((name,m.apply_translation([-9,0,0])) for name,m in
                        spin([('rib' if not i else role,sector(r,r+.22,h-.06,h-.06,.12,.03))],.06*i))


def orient(parts,s,z):
    for role,m in spin(parts,0 if s==1 else pi):
        yield role,m.apply_translation([0,0,z])


def fans():
    for s,z in STATIONS:
        for j in LEAVES:
            yield from orient(leaf(j),s,z)


def stand():
    yield from lock()
    yield 'ishi',block(-11.8,-10.2,-.6,0,-.8,.8)
    yield 'pivot',rod([-9,10,0],[-9,12.38,0],.18)
    yield 'gold',block(-9.35,-8.65,12.38,12.64,-.35,.35)
    for b in range(-10,10,4):
        z = b+2
        for x in (-22,-14):
            yield 'ishi',block(x-.5,x+.5,-.6,0,z-.5,z+.5)
            yield 'red',block(x-.3,x+.3,0,7,z-.3,z+.3)
            for i in range(4):
                w = .45+.21*i
                yield 'gold' if i%2 else 'nuki',block(x-w,x+w,7+i*.25,7.25+i*.25,z-.38,z+.38)
            yield 'keta',block(x-.3,x+.3,8,8.5,b,b+4)
        yield 'tie',block(-24,-12,8.5,9,z-.22,z+.22)
        yield 'red',block(-18.23,-17.77,9,11.7,z-.22,z+.22)
        yield 'ridge',block(-18.23,-17.77,11.7,12,b,b+4)
        for j in range(10):
            u = b+.4*j
            for k in range(24):
                x = -24+.5*k
                yield slope('kawara',x,x+.5,u,u+.4,lambda x,z: 9.3+2.7*(1-abs(x+18)/6)**2,.14)
            for k in range(6):
                x = -24+2*k
                yield slope('taruki',x,x+2,u+.13,u+.27,lambda x,z: 9+2.7*(1-abs(x+18)/6)**2,.3)
            yield 'board',block(-10.2,0,-.3,0,u,u+.4)
            yield "approach",block(-15,-11.8,-.3,0,u,u+.4)
            if abs(u+.2)>.8:
                yield "board",block(-11.8,-10.2,-.3,0,u,u+.4)
            if j%2:
                yield 'ink',block(-12.24,-12.16,7,9,u+.16,u+.24)
                yield 'amber',block(-12.43,-11.97,6.2,7,u-.03,u+.43)
        for j in range(8):
            x,h = -15-j,.5*j
            yield 'riser',block(x-1,x,-.55,h,b,b+4)
            for k in range(4):
                yield 'board',block(x-1+k*.25,x-.75+k*.25,h,h+.1,b,b+4)
            yield 'seat',block(x-.95,x-.48,h+.1,h+.47,b+.2,b+3.25)
            yield 'tread',block(x-1,x-.5,h+.1,h+.35,b+3.25,b+4)


def members():
    for s,z in STATIONS:
        yield from orient(stand(),s,z)
    yield from fans()
