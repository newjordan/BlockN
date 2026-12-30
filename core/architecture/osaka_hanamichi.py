"""Osaka flower roads: imagined outdoor kabuki theatre. Prescribed lifts, Y up."""
from . import osaka
from .garan import place, gallery
from .kigumi import block
from .takayama_shishi import oval

SITES = [(s*4.5,-28-6*j) for j in range(10) for s in (-1,1)]


def guide(flare=.11):
    """Two driven gibs close the cheeks onto a parallel-travel dovetail."""
    if not .06 <= flare <= .16:
        raise ValueError('tail flare')
    tail = block(0,.4,.2,3.8,-1,1)
    tail.vertices[:,2] *= .14+flare*tail.vertices[:,0]/.4
    yield 'tail',tail
    yield 'back',block(.4,.65,0,3.8,-.75,.75)
    for s in (-1,1):
        for role,a,b in [('jaw',.14,.43),('gib',.43,.57),('wall',.57,.75)]:
            m = block(0,.4,0,3.8,*sorted((s*a,s*b)))
            x,y,z = m.vertices.T
            z[z==s*.14] += s*flare*x[z==s*.14]/.4
            z[z==s*.43] += s*.08*y[z==s*.43]/3.8
            yield role,m


def corners(mobile):
    for s in (-1,1):
        for z in (-1.95,1.95):
            stock = list(guide())
            yield from place(stock[:1] if mobile else stock[1:],s*2.6,z,2 if s<0 else 0)


def platform():
    yield from corners(True)
    for z in (-1.95,1.95):
        for x in (-2.4,2.4):
            yield 'leg',block(x-.2,x+.2,.2,3.8,z-.2,z+.2)
            yield 'foot',block(x-.2,x+.2,0,.2,z-.2,z+.2)
        yield 'bearer',block(-2.6,2.6,3.8,4.1,z-.2,z+.2)
    for i in range(-4,5):
        yield 'rib',block(.6*i-.08,.6*i+.08,4.1,4.32,-2.98,2.98)
    for i in range(24):
        z = -2.98+i*.248
        yield 'maple',block(-2.6,2.6,4.32,4.43,z,z+.248)
    for s in (-1,1):
        x = s*2.46
        for i in range(-2,3):
            z = i*1.35
            yield 'red',block(x-.08,x+.08,4.43,5.52,z-.08,z+.08)
            yield oval('lamp',[x,5.98,z],[.24,.32,.24])
        yield 'red',block(x-.11,x+.11,5.52,5.66,-2.98,2.98)


def moving():
    for x,z in SITES:
        yield from place(platform(),x,z)


def members():
    yield from osaka.members()
    yield 'court',block(-43,43,-.4,0,-91,-23)
    yield 'dais',block(-22,22,0,4.43,-25,-23)
    for x,z in SITES:
        yield from place(corners(False),x,z)
    yield from stands()
    yield from moving()


def stands():
    for s in (-1,1):
        yield from place(gallery(-32,32),s*33,-55,1)
        for i in range(14):
            x,h = s*(11+1.25*i),1.5+.46*i
            for j in range(16):
                z = -87+4*j
                for k in (-1,1):
                    a = x+.44*k
                    yield 'post',block(a-.1,a+.1,0,h,z,z+.2)
                    if j==15:
                        yield 'post',block(a-.1,a+.1,0,h,z+3.8,z+4)
                    yield 'bench',block(a-.1,a+.1,h,h+.19,z,z+4)
                for k in range(10):
                    b = z+.4*k
                    yield 'board',block(x-.625,x+.625,h+.19,h+.3,b,b+.4)
                    yield ('jade' if (i+j)%3 else 'red'),block(x-.35,x+.35,h+.3,h+.42,b+.02,b+.38)
