"""Mio — imagined Seto Inland Sea tide register, metres Y up. Driven tide, not a buoyancy solver."""
from math import sin, cos, pi
from .garan import place
from .woolhall import block, cut_stock, brace

STATIONS = range(-42,43,14)


def guide(t=.06):
    """Box guide through two piles. Wedges widen away from the outer pile faces."""
    y = [7,7.3,7.5,7.8]
    xs = [-3.6,-3.16,-3,-.24,.24,3,3.16,3.6]
    # Close both sides of the sliding eye without a seam through the cheeks.
    rail = cut_stock(xs,y,[-.32,-.24,.24,.32],lambda i,j,k: not (
        i==3 and k==1 or i in (1,5) and j==1))
    for s in (-1,1):
        x = 2.5*s
        yield 'pile',cut_stock([x-.5,x+.5],[-5,7,7.8,16],[-.5,-.32,.32,.5],
                               lambda i,j,k: j!=1 or k!=1)
        key = block(min(3*s,3.16*s),max(3*s,3.16*s),7.3,7.5,-.86,.86)
        for m in (key,rail):
            for v in m.vertices:
                if abs(v[0]-3.16*s)<1e-7:
                    v[0] += s*t*v[2]
        yield 'kusabi',key
    yield 'guide',rail


def indicator():
    for j in range(32):
        m = block(0,1,-.75,.75,.26,1.94)
        for v in m.vertices:
            a = pi*(j+v[0])/16
            v[0],v[2] = v[2]*sin(a),v[2]*cos(a)
        yield 'start' if not j else 'float',m
    yield 'hub',block(-.34,.34,.75,.96,-.34,.34)
    for j in range(40):
        yield 'red' if j%2 else 'plaster',block(-.2,.2,.96+j*.25,1.21+j*.25,-.2,.2)
    for j in range(12):
        w = .55+.74*sin(pi*(j+.5)/12)
        yield 'ink' if j%4==0 else 'coral',block(-w,w,10.96+j*.2,11.16+j*.2,-w,w)


def action():
    yield 'sea',block(-56,56,-.12,0,-9,15)
    for x in STATIONS:
        yield from place(indicator(),x,0)


def hip():
    for j in range(16):
        for i in range(32):
            m = block(i/16-1,(i+1)/16-1,0,.16,.5+j*.35,.85+j*.35)
            x,y,z = m.vertices.T
            y += 17+5*((6.1-z)/5.6)**2+1.2*x**8*z/6.1
            x *= z
            yield 'kawara',m
            if i%4==1:
                rafter = m.copy()
                rafter.vertices[:,1] -= .16
                yield 'taruki',rafter


def tower():
    yield from guide()
    for s in (-1,1):
        x = 2.5*s
        for j in range(6):
            w = .54+.29*j
            yield 'gold' if j%2 else 'red',block(x-.55,x+.55,16+j/6,16+(j+1)/6,-w,w)
        for j in range(21):
            a = 1.5 if j%5==0 else 1.74
            yield 'gold',block(min(a*s,2*s),max(a*s,2*s),9+j*.25,9.09+j*.25,-.12,.12)
    for k in range(4):
        yield from place(hip(),0,0,k)
        yield from place([('red',block(-3,3,17,17.5,1.7,2.05)),
                          ('red',block(-2,2,17.5,20.08,1.7,1.86))],0,0,k)
    yield 'cap',block(-.54,.54,21.85,22,-.54,.54)
    for j in range(13):
        w = .12+.63*(1-j/13)*(1 if j%2 else .65)
        yield 'gold',block(-w,w,22+j*.22,22.22+j*.22,-w,w)


def promenade():
    for x in range(-49,50,7):
        for z in (6,12):
            yield 'red',block(x-.33,x+.33,-5,10,z-.33,z+.33)
            for s in (-1,1):
                yield 'brace',brace(x,1,z,2.7*s,2.8)
            for j in range(4):
                w = .4+.29*j
                yield 'gold' if j%2 else 'red',block(x-w,x+w,10+j*.25,10.25+j*.25,z-.42,z+.42)
            if x==49:
                continue
            yield 'nuki',block(x,x+7,3.8,4.3,z-.21,z+.21)
            yield 'red',block(x,x+7,5.7,5.86,z-.12,z+.12)
            yield 'seat',block(x+.8,x+6.2,4.55,5.09,z-.42,z+.42)
            for j in range(1,34):
                a = x+.2*j
                yield 'renji',block(a-.03,a+.03,5.09,5.7,z-.06,z+.06)
            for j in range(5):
                a = x+1.1+1.2*j
                yield 'amber',block(a-.31,a+.31,8.4,9.6,z-.31,z+.31)
                yield 'ink',block(a-.05,a+.05,9.6,11,z-.05,z+.05)
    for i in range(-200,200):
        yield 'board',block(i/4,i/4+.25,4.3,4.55,5,13)
        for s in (-1,1):
            for j in range(16):
                a,b = sorted((9+s*j*.32,9+s*(j+1)*.32))
                m = block(i/4,i/4+.25,0,.15,a,b)
                x,y,z = m.vertices.T
                y += 11+3*(1-abs(z-9)/5.12)**2+.9*(x/50)**12
                yield 'kawara',m
    for z in (6,12):
        yield 'lintel',block(-50,50,11,11.5,z-.4,z+.4)
    yield 'ridge',block(-50,50,14,14.6,8.75,9.25)


def members():
    yield from promenade()
    for x in STATIONS:
        yield from place(tower(),x,0)
    yield from action()
