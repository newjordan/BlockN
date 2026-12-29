"""Hallstatt Salz — speculative lakeside salt incline and weighing loft, Y up.
Track coordinates follow the 5:12 grade. Dogs lift normal to the bed.
"""
from .kigumi import block
from .woolhall import cut_stock, brace
from .garan import slope


LANES = (-35,-21,-7,7,21,35)
STOPS = (-15,10,0,18,-8,6)


def grade(z):
    return [[12/13,-5/13,0,0],[5/13,12/13,0,20],[0,0,1,z],[0,0,0,1]]


def sockets():
    for z in (-1,1):
        rack = cut_stock([-.75,-.2,.2,.75],[-.6,-.4,0],[-.38,-.16,.16,.38],
                         lambda i,j,k: (i,j,k)!=(1,1,1))
        for p in rack.vertices:
            if p[1]==-.4 and abs(p[0])==.2:
                p[0]*=.6
        yield 'rack',rack.apply_translation((0,0,z))


def brake(lift=0):
    """The two through guides remain engaged even at full release."""
    if not 0<=lift<=.5:
        raise ValueError('lift outside guide travel')
    yield 'yoke',cut_stock([-.44,-.2,.2,.44],[.3,.8],[-2.3,-1.16,-.84,.84,1.16,2.3],
                           lambda i,j,k: not (i==1 and k in (1,3)))
    for z in (-1,1):
        dog = cut_stock([-.3,-.2,.2,.3],[-.4,0,.3,.8,1],[-.16,.16],
                        lambda i,j,k: j==3 or i==1)
        dog.vertices[dog.vertices[:,1]==-.4,0]*=.6
        yield 'dog',dog.apply_translation((0,lift,z))


def tram(stop):
    for i in range(-26,27):
        for role,m in sockets():
            yield role,m.apply_translation((1.5*i,0,0))
    for s in (-1,1):
        z = s*2
        yield 'rail',block(-39.75,39.75,-.6,0,z-.3,z+.3)
        yield 'runner',block(stop-1,stop+5,0,.3,z-.24,z+.24)
    for role,m in brake():
        yield role,m.apply_translation((stop,0,0))
    for i in range(10):
        x = stop+.6+i*.42
        yield 'deck',block(x,x+.42,.3,.58,-2.3,2.3)
    for j in range(5):
        h = .58+.33*j
        for s in (-1,1):
            z = s*2.2
            yield 'bin',block(stop+.6,stop+4.8,h,h+.32,z-.1,z+.1)
        for x in (stop+.7,stop+4.7):
            yield 'bin',block(x-.1,x+.1,h,h+.32,-2.1,2.1)
    for i in range(5):
        for j in range(-3,4):
            x = stop+1.2+.75*i
            yield 'salt',block(x-.37,x+.37,.58,2.2-.15*abs(j),.58*j-.28,.58*j+.28)


def shed(stop):
    yield from tram(stop)
    for x in range(-39,40,3):
        yield 'sleeper',block(x-.4,x+.4,-1,-.6,-5.6,5.6)
        for s in (-1,1):
            z = s*5
            yield 'stud',block(x-.21,x+.21,-.6,4,z-.21,z+.21)
        yield 'tie',block(x-.22,x+.22,4,4.4,-5.5,5.5)
        yield 'king',block(x-.18,x+.18,4.4,7.3,-.18,.18)
        for s in (-1,1):
            yield slope('rafter',x-.18,x+.18,*sorted((0,6*s)),lambda a,b:7.3-.58*abs(b),.3)
    for s in (-1,1):
        for i in range(159):
            x = -39.75+i*.5
            for j in range(20):
                yield slope('copper' if j in (0,18) else 'shake',x,x+.5,
                            *sorted((s*j*.3,s*(j+1)*.3)),lambda a,b:7.6-.58*abs(b),.1)
        for a,b in ((2.4,4.75),(5.25,5.6)):
            yield 'walk',block(-39.75,39.75,-.6,-.36,*sorted((s*a,s*b)))
        yield 'guard',block(-39.75,39.75,2,2.2,s*5.30-.1,s*5.30+.1)


def members():
    for z,n in zip(LANES,STOPS):
        for role,m in shed(1.5*n):
            yield role,m.apply_transform(grade(z))
        for u in range(-39,40,3):
            x,h = (12*u+5)/13,20+(5*u-12)/13
            for w in (z-4,z+4):
                yield 'ishi',block(x-.55,x+.55,-.8,0,w-.55,w+.55)
                yield 'pier',pier(x,w,h)
                if u<39:
                    yield 'web',brace(x,h-3,w,36/13,3+15/13)
            for j in range(5,int(h)-1,5):
                yield 'belt',block(x-.22,x+.22,j,j+.35,z-4,z+4)
    yield from loft()


def pier(x,z,h):
    m = block(x-.3,x+.3,0,h,z-.3,z+.3)
    top = m.vertices[:,1]>0
    m.vertices[top,1] += (m.vertices[top,0]-x)*5/12
    return m


def loft():
    for z in range(-42,43,7):
        for x in (39,52):
            yield 'ishi',block(x-.9,x+.9,-.8,0,z-.9,z+.9)
            yield 'tower',block(x-.51,x+.51,0,44,z-.51,z+.51)
            for j in range(7,43,7):
                if z<42:
                    yield 'web',brace(0,j-7,0,7,7).apply_transform(
                        [[0,0,-1,x],[0,1,0,0],[1,0,0,z],[0,0,0,1]])
                    yield 'belt',block(x-.3,x+.3,j-.45,j,z,z+7)
        for h in (7,14,21,28,34.6,44):
            yield 'tie',block(37,53,h-.65,h,z-.32,z+.32)
        yield 'king',block(44.65,45.30,44,52,z-.35,z+.35)
        for s in (-1,1):
            yield slope('rafter',*sorted((45,45+9*s)),z-.3,z+.3,lambda a,b:52-abs(a-45),.5)
    for i in range(336):
        z = i/4-42
        yield 'deck',block(36.7,54,34.6,35,z,z+.25)
        for j in range(-18,18):
            x = 45+j*.5
            yield slope('copper' if j%9==0 else 'slate',x,x+.5,z,z+.25,lambda a,b:52.5-abs(a-45),.14)
