"""Imagined Finnish lake opera: pleated spruce shell on a half wheel of piles."""
from math import pi, sin, atan2, hypot
from .hida_school import rotation, sector
from .kigumi import block
from .woolhall import cut_stock

BAY = pi/32


def splice():
    """Twin flitches with teeth offset a half pitch and square vertical drifts."""
    for side in (-1,1):
        z = .19*side
        dx = .15*side
        xs = [-2, -1.5+dx, -1.27+dx, -1.13+dx, *[dx+.3*i for i in range(-3,4)],
              1.13+dx,1.27+dx,1.5+dx,2]
        ys = [0,.3,.5,.8]
        zs = [z-.19,z-.07,z+.07,z+.19]
        def lower(i,j,k):
            return i==0 or (i<13 and (j==0 or (j==1 and i in (4,6,8))))
        for role,low in [('heel',True),('hook',False)]:
            yield role,cut_stock(xs,ys,zs,lambda i,j,k: lower(i,j,k)==low and
                                 not (k==1 and i in (2,11)))
        for x in (-1.2+dx,1.2+dx):
            yield 'drift',block(x-.07,x+.07,-.16,.96,z-.07,z+.07)


def peak(i):
    return 34+5*sin(i*BAY)-(6 if i%2 else 0)


def bent(i):
    for r in (10,46):
        if r==10 and i%4:
            yield 'hanger',block(r-.3,r+.3,18.5,19,-.3,.3)
            continue
        yield 'mast',block(r-.42,r+.42,-3,19,-.42,.42)
    for a,b in ((9.5,26),(30,46.5)):
        yield 'tie',block(a,b,19,19.8,-.38,.38)
    for role,m in splice():
        yield role,m.apply_translation([28,19,0])
    for side in (-1,1):
        chord = block(0,19,0,.58,-.23,.23)
        chord.vertices[:,1] += peak(i)+(20-peak(i))*chord.vertices[:,0]/18
        if side<0:
            chord.apply_transform(rotation(pi))
        yield 'chord',chord.apply_translation([28,0,0])
    for d in range(-15,16,3):
        top = peak(i)+(20-peak(i))*abs(d)/90
        web = block(-.15,.15,19.8,top,-.14,.14)
        web.vertices[:,0] += 28+d*(.2+.8*(top-web.vertices[:,1])/(top-19.8))
        yield 'fan',web
    for r in (10,46):
        yield 'shoe',block(r-.5,r+.5,19.8,20.25,-.32,.32)


def shell(i):
    for k in range(8):
        u = BAY*(i+k/8)
        for j in range(76):
            r = 9+j*.5
            panel = sector(r,r+.5,0,.26 if not k else .14,u,u+BAY/8)
            for p in panel.vertices:
                f = (atan2(p[2],p[0])-u)*8/BAY
                h = peak(i)+(peak(i+1)-peak(i))*(k+f)/8
                p[1] += h+.58+(20-h)*abs(hypot(p[0],p[2])-28)/18
            yield 'seam' if not k else 'copper',panel


def tiers(i):
    a,b = BAY*i,BAY*(i+1)
    for j in range(36):
        r,h = 12+.9*j,.35*j
        if j%4==0:
            yield 'pile',sector(r,r+.4,-3,h+2.46,a-.006,a+.006)
        yield 'bearer',sector(r,r+.9,h-.58,.4,a-.008,a+.008)
        for k in range(4):
            s = r+.225*k
            yield 'board',sector(s,s+.225,h-.18,.18,a,b)
        if i%4==0:
            yield 'tread',sector(r+.45,r+.9,h,.175,a,b)
        else:
            yield 'bench',sector(r+.31,r+.77,h+.38,.09,a,b)
            yield 'velvet',sector(r+.77,r+.85,h+.38,.56,a,b)
            for f in (.15,.5,.85):
                q = a+BAY*f
                yield 'leg',sector(r+.36,r+.74,h,.38,q-.002,q+.002)


def members():
    for i in range(33):
        for role,m in bent(i):
            yield role,m.apply_transform(rotation(i*BAY))
        if i==32:
            for role,m in tiers(i):
                if role in ('pile','bearer'):
                    yield role,m
        if i<32:
            yield from shell(i)
            yield from tiers(i)
            for r in (10,46):
                for y in (14,18.5):
                    yield 'ring',sector(r-.23,r+.23,y,.5,i*BAY,(i+1)*BAY)
    # Forestage and stepped bank of wooden resonators across the lake backdrop.
    for i in range(32):
        yield 'apronwood',sector(.25,9.5,.72,.18,i*BAY,(i+1)*BAY)
        yield 'joist',sector(.25,9.5,.34,.38,i*BAY,i*BAY+.03)
        yield 'pile',sector(8,8.3,-3,3.34,i*BAY,i*BAY+.03)
    for i in range(-80,80):
        x = i*.25
        yield 'board',block(x,x+.25,.72,.9,-16,0)
        if i%8==0:
            yield 'joist',block(x,x+.23,.34,.72,-16,0)
            for z in (-16,-11,-6,-1):
                yield 'pile',block(x,x+.23,-3,.34,z,z+.26)
    for i in range(-32,33):
        x = i*.6
        h = 39-abs(i)*.53-8*abs(sin(i*pi/16))
        yield 'pipe',block(x-.28,x+.28,.9,h,-15.8,-15)
        for y in (3,6,h-1):
            yield 'brass',block(x-.28,x+.28,y,y+.24,-15,-14.9)
        yield 'mouth',block(x-.2,x+.2,4,5,-15,-14.96)
