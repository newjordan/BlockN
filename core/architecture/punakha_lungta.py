"""Lungta: speculative Bhutanese festival bazam, twin cloisters around a flag nave."""
from .dzong import tower
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock


def comb():
    """Eight cedar leaves. Two shear teeth at each bed, draw pins taper down."""
    zs = [-10,-8.2,-7.8,-6,-5,-4,-3,-2.2,-1.8]
    for n in range(8):
        y = n-8
        def keep(i,j,k):
            if i==1 and k in (1,7):
                return False
            if k in (3,5):
                return j!=0 or not n
            return j!=2
        m = cut_stock([-.43,-.14,.14,.43],[y,y+.24,y+1,y+1.24],zs+[2.75*(n+1)],
                      lambda i,j,k: keep(i,j,k) and (n<7 or j<2))
        x,h,_ = m.vertices.T
        inner = abs(x)<.2
        x[inner] *= 1+.045*h[inner]
        yield ('cedar','ochre')[n%2],m
    for z in (-8,-2):
        m = block(-.14,.14,-8,0,z-.2,z+.2)
        m.vertices[:,0] *= 1+.045*m.vertices[:,1]
        yield 'drawpin',m


def bank():
    yield 'ishi',block(-29,29,-22,-8,-22,0)
    yield 'ishi',block(-29,29,-8,0,-22,-10)
    for x in range(-10,11):
        yield from place(comb(),x,0)
    for side in (-1,1):
        a,b = sorted((10.5*side,29*side))
        yield 'ishi',block(a,b,-8,0,-10,0)
        for role,m in tower(8,8,5):
            yield role,m.apply_translation([19.5*side,2,-12])
    yield 'threshold',block(-8.3,8.3,0,1.1,-22,-10)
    yield 'threshold',block(-8.3,8.3,1.1,2,-22,-10)
    for j in range(6):
        yield 'tread',block(-5.7,5.7,1.1,2-.15*j,-10+.4*j,-9.6+.4*j)


def aisle(c):
    def pitch(x,z):
        return 8.8-.44*abs(x-c)
    for j in range(19):
        z = 4*j-36
        for x in (c-2,c+2):
            yield 'vermilion',block(x-.2,x+.2,1.1,5.1,z-.2,z+.2)
            for i,role in enumerate(('jade','gold','vermilion')):
                w = .34+.28*i
                yield role,block(x-w,x+w,5.1+i*.25,5.35+i*.25,z-.26,z+.26)
            if abs(x)==10 and j<18:
                yield 'rail',block(x-.15,x+.15,2.35,2.55,z+.2,z+3.8)
                for k in range(13):
                    u = z+.35+.275*k
                    yield 'jade',block(x-.07,x+.07,1.1,2.35,u-.06,u+.06)
        yield 'tie',block(c-3.4,c+3.4,5.85,6.2,z-.19,z+.19)
        for i in (-3,-2,-1,-.25,.25,1,2,3):
            x = c+i
            m = block(x-.11,x+.11,6.2,7,z-.14,z+.14)
            top = m.vertices[:,1]>6.5
            m.vertices[top,1] = pitch(m.vertices[top,0],0)
            yield 'ochre',m
            if not j:
                yield slope('purlin',x-.13,x+.13,-37,37,pitch,.22)
    for a in (c-3.5,c):
        for j in range(148):
            z = -36.75+j*.5
            yield slope('rafter',a,a+3.5,z-.1,z+.1,lambda x,z:pitch(x,z)+.22,.16)
        for j in range(296):
            z = -37+j*.25
            for i in range(14):
                x = a+i*.25
                yield slope('shake' if (i+j)%4 else 'slate',x,x+.25,z,z+.25,
                            lambda x,z:pitch(x,z)+.38,.12)
    yield 'gold',block(c-.14,c+.14,9.3,9.52,-37,37)


def members():
    yield 'river',block(-37,37,-23,-20,-30,30)
    yield from place(bank(),0,-30)
    yield from place(bank(),0,30,2)
    for x in range(-10,11):
        for a,b in ((-40,-10),(-10,10),(10,40)):
            yield 'stringer',block(x-.4,x+.4,0,.9,a,b)
    for i in range(320):
        z = -40+i*.25
        yield 'board',block(-10.5,10.5,.9,1.1,z,z+.25)
    for c in (-8,8):
        yield from aisle(c)
    for j in range(17):
        z = -32+j*4
        def sag(x,z):
            return 4.6+1.4*(x/4.6)**2
        for i in range(20):
            x = -4.6+.46*i
            yield slope('cord',x,x+.46,z-.03,z+.03,sag,.06)
            role = ('indigo','plaster','vermilion','jade','gold')[(i+j)%5]
            yield slope(role,x,x+.46,z-.02,z+.02,lambda x,z:sag(x,z)-.77,.77)
