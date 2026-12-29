"""Imagined Iyo moon theatre. Seven suspended hinoki stages, metres, Y up."""
from math import pi, sin, cos
from .akita import rod
from .kigumi import block, sori, tokyo
from .woolhall import cut_stock

RAYS = range(-4,5)


def root(i, draw=.07):
    """Shear the fitted sleeve, transverse taper and ray together in plan."""
    y = [-.4,-.14,.14,.4]
    z = [-.8,-.12,.12,.8]
    sleeve = cut_stock([-.4,-.22,.22,.4],[-.65,*y,.65],z,
                       lambda a,b,c: b in (0,4) or a!=1 and (b!=2 or c!=1))
    arm = cut_stock([-.22,.22],[*y[:2],0,*y[2:]],[-2,*z,9,9.6,10],
                    lambda a,b,c: not (c==2 and b in (1,2) or c==5 and b>=2))
    key = block(-.475,.475,-.14,.14,-.12,.12)
    for role,m in [('sleeve',sleeve),('ray',arm),('draw',key)]:
        for p in m.vertices:
            if abs(p[2])==.12:
                p[2] *= 1+draw*p[0]/.12
            p[0] += i*(1+.06*p[2])
        yield role,m


def fan():
    for i in RAYS:
        yield from root(i)
    # Each trench follows its own ray, not a uniform skew of the comb.
    xs = [-7,*[i*1.54+d for i in RAYS for d in (-.22,.22)],7]
    comb = cut_stock(xs,[-.4,0,.4],[9,9.6],lambda a,b,c: b or not a%2)
    for p in comb.vertices:
        if abs(p[0])<7:
            p[0] += round(p[0]/1.54)*.06*(p[2]-9)
    yield 'comb',comb


def stage():
    yield from fan()
    for j in range(36):
        z = 1+j*.25
        m = block(-1,1,.4,.56,z,z+.248)
        m.vertices[:,0] *= 4.65+.24*m.vertices[:,2]
        yield 'board',m
    for s in (-1,1):
        x = 6.65*s
        yield 'stay',rod((x,0,9.3),(4*s,13,-2),.105)
        for k in range(19):
            z = 1+k*.48
            u = s*(4.48+.24*z)
            yield 'rail',rod((u,.56,z),(u,1.63,z),.064)
        for y in (.87,1.54):
            yield 'rail',rod((s*4.72,y,1),(s*6.64,y,10),.094)
        for z in (2,8):
            yield 'pillar',block(s*4-.16,s*4+.16,.56,6.23,z-.16,z+.16)
            yield from tokyo(s*4,6.23,z,1 if z==8 else -1)
            if s==1:
                yield 'nuki',block(-4.35,4.35,6.87,7.1,z-.12,z+.12)
        yield 'tie',block(s*4-.12,s*4+.12,6,6.23,1,9)
    for r,m in sori(6,5,4.9,3.8,6.6,7):
        yield r,m.apply_translation([0,0,5])
    yield 'ridge',block(-1.52,1.52,10.4,10.9,4.87,5.13)
    yield 'moon',rod((0,3.5,1.84),(0,3.5,2),2.25)
    for k in range(48):
        def point(t):
            return (2.25*cos(t),3.5+2.25*sin(t),2)
        yield 'gold',rod(point(k*pi/24),point((k+1)*pi/24),.09)
    yield 'lintel',block(-4,4,5.75,6,1.8,2.1)


def palace(n):
    h = 5*n
    for r,m in stage():
        yield r,m.apply_translation([0,h,0])
    yield 'threshold',block(-3.7,3.7,h+.65,h+.77,-2.5,1.1)
    yield 'sill',block(-8,8,h-1.1,h-.65,-.85,.85)
    for x in range(-8,9,4):
        for z in (-14,-8,-2,0):
            yield 'ishi',block(x-.62,x+.62,-1,0,z-.62,z+.62)
            yield 'pillar',block(x-.29,x+.29,0,h-1.1 if z==0 else h+13,z-.29,z+.29)
    for j in range(n+2):
        y = 5*j
        for z in (-14,-8,-2):
            yield 'nuki',block(-8.6,8.6,y+.12,y+.52,z-.16,z+.16)
        for k in range(48):
            z = -14.5+.25*k
            yield 'board',block(-8.4,8.4,y+.52,y+.68,z,z+.248)
        for s in (-1,1):
            for z in (-14,-8):
                yield 'brace',rod((s*8,y+.5,z),(s*8,y+5.3,z+6),.14)
            yield 'tie',block(s*8-.16,s*8+.16,y+.12,y+.52,-15,.4)
        if j<n:
            yield 'nuki',block(-8.4,8.4,y+.12,y+.52,-.16,.16)
            for x in range(-8,8,4):
                yield 'brace',rod((x,y+.45,0),(x+4,min(h-1.1,y+5.3),0),.15)
        for x in range(-8,8,4):
            for z in (-14,-2):
                if j==n and z==-2 and abs(x+2)<4:
                    continue
                yield 'paper',block(x+.25,x+3.75,y+.68,y+4.96,z-.08,z+.08)
                for k in range(11):
                    u = x+.3+k*.34
                    yield 'renji',block(u,u+.06,y+.68,y+5,z-.11,z+.11)
                for k in range(7):
                    v = y+.9+k*.62
                    yield 'renji',block(x,x+4,v,v+.065,z-.12,z+.12)
    for level in range(n):
        y = h+12+level*5
        a,b = 10-level,9-level
        if level:
            yield 'plaster',block(2-a,a-2,y-2,y,-6-b,b-10)
        yield 'tie',block(2-a,a-2,y+3.54,y+3.68,-6-b,b-10) if level<n-1 else block(-1,1,y+6.9,y+7,-8.1,-7.9)
        for s in (-1,1):
            yield 'nuki',block(1-a,a-1,y-5.2,y-4.8,-8+s*(b-1.5)-.2,-8+s*(b-1.5)+.2)
            for k in range(9):
                x = (a-2)*(k-4)/4
                z = -8+s*(b-1.5)
                yield 'pillar',block(x-.14,x+.14,y-5,y-.64,z-.14,z+.14)
                if s==1:
                    yield 'tie',block(x-.13,x+.13,y-5.3,y-4.85,-8-b+1,-8+b-1)
                yield from tokyo(x,y-.64,z,s)
            yield 'rail',block(-a,a,y-.33,y-.12,-8+s*b-.1,-8+s*b+.1)
        for r,m in sori(a,b,3 if level<n-1 else b-.1,3.6 if level<n-1 else 7,y,8):
            yield r,m.apply_translation([0,0,-8])
    yield 'ridge',block(-1.6,1.6,y+7,y+7.6,-8.16,-7.84)
    yield 'gold',rod((0,y+7.6,-8),(0,y+11,-8),.14)


def members():
    for i in range(-3,4):
        for r,m in palace(5-abs(i)):
            yield r,m.apply_translation([21*i,0,-abs(i)*3])
