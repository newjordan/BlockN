"""Cartabón — conjectural Chiloé shipwrights' basilica. Y up, metres."""
from math import pi, sin, cos
from .chiloe_costilla import STATIONS, beacon
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock


def knee(pin=.1):
    """Grown crook with perpendicular flush tongues. Bore after seating both arms."""
    if not .06 <= pin <= .16:
        raise ValueError('drift half-width outside cheek allowance')
    def cuts(c):
        return [c-.3,c-pin,c+pin,c+.3]
    x = [5,*cuts(6.2),9,*cuts(9.5)[1:3],10]
    y = [6,*cuts(7.2),10,*cuts(10.5)[1:3],11]
    z = [-.45,-.2,.2,.45]
    def body(i,j,k):
        if i<5 and j<5:
            return True
        return k==1 and ((i>=5 and 1<=j<=3 and (i,j)!=(6,2)) or
                         (j>=5 and 1<=i<=3 and (i,j)!=(2,6)))
    m = cut_stock(x,y,z,body)
    # Fan the two free edges into a concave circular throat. Interior
    # surface grid follows concentric arcs around the bearing corner.
    for p in m.vertices:
        u,v = 9-p[0],10-p[1]
        if u>0 and v>0:
            # Keep the throat tessellation independent of drill size.
            if abs(u-2.8)<.2: u = 2.8+(.1 if u>2.8 else -.1)
            if abs(v-2.8)<.2: v = 2.8+(.1 if v>2.8 else -.1)
            a = pi/2*v/(u+v)
            r = max(u,v)
            p[:2] = 9-r*(1-sin(a)),10-r*(1-cos(a))
    yield 'crook',m
    yield 'column',cut_stock(x[5:],[0,*y[1:6]],z,
        lambda i,j,k:not (1<=j<=3 and k==1 or i==1 and j==2))
    yield 'hammer',cut_stock(x,y[5:],z,
        lambda i,j,k:not (1<=i<=3 and k==1 or i==2 and j==1))
    for a,b in [(9.5,7.2),(6.2,10.5)]:
        yield 'drift',cut_stock([a-pin,a+pin],[b-pin,b+pin],[-.6,*z,.6],lambda *_:True)


def side():
    yield from knee()
    def arc(i,a,b,d):
        m = block(i,i+1,a,b,-d,d)
        for p in m.vertices:
            t = p[0]*pi/80
            p[:2] = p[1]*sin(t),11+p[1]*cos(t)
        return m
    for i in range(40):
        yield 'rib',arc(i,6,6.68,.36)
        yield 'honey' if i%4 else 'cream',arc(i,6.68,6.8,1.5)
    # Two independent roof pitches leave a band of high lights.
    for a,b,h,pitch in [(0,11,21,.55),(10,17,10,.4)]:
        def height(x,z=None):
            return h-pitch*(x-a)
        if a:
            yield 'mast',block(15,15.8,0,7,-.4,.4)
            start,end,base = 15,15.8,7
        else:
            yield 'mast',block(9,9.8,11,15,-.4,.4)
            start,end,base = 9,9.8,15
        plate = block(start,end,base,base+.5,-1.5,1.5)
        top = plate.vertices[:,1]>base
        plate.vertices[top,1] = height(plate.vertices[top,0])
        yield 'plate',plate
        yield slope('spar',a,b,-.28,.28,height,.48)
        for i in range(2*(b-a)):
            u = a+i*.5
            for j in range(8):
                v = j*.375-1.5
                yield slope(('sea','fog','slate')[(i+j//2)%3],u,u+.5,v,v+.375,
                            lambda x,z:height(x)+.48,.14+.03*(j%2))
    for a,h,H in [(9,11,15.5),(15,0,7.6)]:
        for j in range(6):
            u = j*.5-1.5
            for k in range(16):
                c = 'cream' if k in (1,14) else 'glass' if j in (0,1,4,5) and 4<=k<=12 else 'blue'
                yield c,block(a+.88,a+1,h+(H-h)*k/16,h+(H-h)*(k+1)/16,u,u+.5)
    for j in range(2):
        v = j*1.5-1.45
        yield 'seat',block(1.8,5.5,.55,.7,v,v+.6)
        yield 'back',block(1.8,5.5,.7,1.3,v,v+.1)
        for x in (2,5):
            yield 'foot',block(x,x+.2,0,.55,v,v+.6)


def members():
    yield 'ground',block(-34,34,-1,-.4,-61,49)
    yield 'deck',block(-16,16,-.4,0,-46,38)
    yield 'runner',block(-1.55,1.55,0,.04,-44,32)
    for z in STATIONS:
        for turn in (0,2):
            yield from place(side(),0,z,turn)
    for z in (-37.5,37.5):
        for i in range(-64,64):
            x = (i+.5)/4
            h = 21-.55*abs(x) if abs(x)<10 else 14-.4*abs(x)
            yield 'cream' if i%8 in (0,7) else 'blue',block(x-.125,x+.125,
                5 if z<0 and abs(x)<2 else 0,h,z-.1,z+.1)
    yield from beacon()
    yield 'cream',block(-1.7,1.7,0,1.3,32,34)
    yield 'gold',block(-.18,.18,0,13,36,36.3)
    yield 'gold',block(-3,3,10,10.35,36,36.3)
