"""Maramureș-inspired choir nave. Imagined twisted shingle spires, metres Y up."""
from math import sin, cos, tau
from .akita import rod
from .garan import place
from .hida_school import sector
from .kigumi import block
from .woolhall import cut_stock


def yoke():
    """Opposite quarter twists leave square bearing ends. Drop key across hanger head."""
    steps = [.8+i*.2 for i in range(13)]
    xs = [-4,*[-v for v in reversed(steps)],-.3,.3,*steps,4]
    m = cut_stock(xs,[-.5,.5],[-.5,-.2,.2,.5],lambda i,j,k: i!=14 or k!=1)
    for p in m.vertices:
        x,y,z = p
        a = min(2.4,max(0,abs(x)-.8))*tau/9.6*(1 if x>0 else -1)
        p[:] = x,y*cos(a)-z*sin(a),y*sin(a)+z*cos(a)
    yield 'yoke',m
    yield 'hanger',cut_stock([-.55,-.3,-.12,.12,.3,.55],[-1,-.5,.5,.76,1],
                            [-.55,-.2,.2,.55],lambda i,j,k: j==0 or
                            (k==1 and 1<=i<=3 and not (i==2 and j==2)))
    yield 'key',block(-.12,.12,.5,.76,-.86,.86)


def bell():
    yield from yoke()
    yield 'boss',rod((0,-1.32,0),(0,-1,0),.87)
    yield 'clapper',rod((0,-4.4,0),(0,-1.32,0),.12)
    yield 'boss',rod((0,-4.55,0),(0,-4,0),.32)
    for i in range(36):
        u,v = i*tau/36,(i+1)*tau/36
        for j,(a,b,h,t) in enumerate([(.87,1,-2.8,1.48),(1,1.32,-3.6,.8),(1.32,1.74,-4,.4)]):
            m = sector(b-.16,b,h,t,u,v)
            for p in m.vertices:
                if p[1]>h+t/2:
                    p[[0,2]] *= a/b
            yield 'bronze' if j<2 else 'lip',m


def roofpoint(side,q,t,d,base,height,wide,narrow,twist):
    r = wide+(narrow-wide)*t
    a = side*tau/4+twist*t
    x,z = q*(r+d),r+d
    return x*cos(a)-z*sin(a),base+t*height,x*sin(a)+z*cos(a)


def roof(base,height,wide,narrow,twist,rows):
    for side in range(4):
        def point(q,t,d):
            return roofpoint(side,q,t,d,base,height,wide,narrow,twist)
        for j in range(rows):
            lo,hi = j/rows,(j+1)/rows
            for k in range(24):
                m = block(k/12-1,(k+1)/12-1,lo,hi,0,.11)
                for p in m.vertices:
                    p[:] = point(*p)
                yield 'copper' if k==0 or j in (0,rows-1) else 'kawara',m
            for q in (-1,-.5,0,.5):
                yield 'rib',rod(point(q,lo,-.14),point(q,hi,-.14),.16)


def bay(rank,hand):
    h = 18+rank*3
    for i in range(40):
        x = -8+i*.4
        yield 'board',block(x,x+.4,.6,1,-8,8)
    for z in (-7,-3.6,0,3.6,7):
        yield 'sill',block(-8,8,.16,.6,z-.23,z+.23)
    for side in range(4):
        def facade():
            for i in range(4):
                x = -7.2+3.6*i
                yield 'ishi',block(x-.52,x+.52,0,1,6.68,7.72)
                yield 'post',block(x-.3,x+.3,1,9,6.9,7.5)
                for s in (-1,1):
                    yield 'brace',rod((x,6.5,7.2),(x+s*1.6,9,7.2),.19)
            yield 'tie',block(-7.5,6.9,9,9.6,6.9,7.5)
            yield 'curb',block(-4.1,3.9,13.14,13.6,3.9,4.1)
            for x in (-3.6,3.6):
                yield 'outrigger',block(x-.22,x+.22,h+2.6,h+3,3.25,6.3)
                yield 'brace',rod((x,h+.3,3.6),(x,h+2.6,5.96),.2)
            yield 'curb',block(-6.3,6.1,h+2.32,h+2.6,6.1,6.3)
        yield from place(facade(),0,0,side)
    for x in (-3.6,3.6):
        for z in (-3.6,3.6):
            yield 'mast',block(x-.4,x+.4,1,h+2,z-.4,z+.4)
            yield 'ishi',block(x-.6,x+.6,0,1,z-.6,z+.6)
        yield 'bearing',block(x-.4,x+.4,h-1.1,h-.5,-3.2,3.2)
        for s in (-1,1):
            yield 'brace',rod((x,h-4,s*3.6),(x,h-1.1,s*.65),.23)
    for z in (-3.6,3.6):
        yield 'tie',block(-4,4,h+2,h+2.6,z-.4,z+.4)
    for z in (-6,6):
        for i in range(8):
            x = -7+i*2
            for j in range(9):
                yield 'pipe',rod((x+.17*j-.68,1,z),(x+.17*j-.68,5-abs(j-4)*.66,z),.078)
    for role,m in bell():
        yield role,m.apply_translation((0,h,0))
    yield from roof(9.6,4,7.88,4,0,12)
    yield from roof(h+2.6,4,6.3,3.7,0,8)
    rise = 17+rank*4
    yield from roof(h+6.6,rise,3.7,.22,hand*tau/4,42)
    tip = h+6.6+rise
    yield 'spire',rod((0,tip,0),(0,tip+3,0),.21)
    yield 'spire',rod((-1,tip+2,0),(1,tip+2,0),.13)


def members():
    for i in range(-3,4):
        yield from place(bay(3-abs(i),1 if i%2 else -1),16*i,0)
