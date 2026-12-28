"""Silesian Peace Church fantasy: four gallery arms around a high lantern.
Invented folded-key scarf and suspended tie. Y up, metres.
"""
from .garan import place
from .kigumi import block
from .woolhall import brace, cut_stock


SIGNS = (-1,1)


def suspension():
    """Two half laps share a transverse folded pair; queens hang the outer thirds."""
    for s in SIGNS:
        xs = [-10.4,-4.22,-4.09,-3.91,-3.78,-1.6,-.32,.32,1.6]
        ys = [20,20.32,20.5,20.68,21]
        zs = [-.4,-.17,.17,.4]
        half = cut_stock(xs,ys,zs,lambda i,j,k:
            not (i>=5 and j>=2 or i==6 and j==1 or
                 1<=i<=3 and k==1 or i==2 and j in (1,2)))
        if s==1:
            half.vertices[:] = [0,41,0]-half.vertices*[1,1,-1]
        yield 'lap',half
        x = s*4
        queen = cut_stock([x+t for t in (-.38,-.22,-.09,.09,.22,.38)],
            [19.72,20.32,20.68,21,26.4],zs,lambda i,j,k:
            j==3 or (1<=i<=3 and k==1 and not (j==1 and i==2)))
        v = queen.vertices
        top = v[:,1]>26
        v[top,1] = 30-.9*abs(v[top,0])
        yield 'queen',queen
        yield 'pin' ,block(x-.09,x+.09,20.32,20.68,-.63,.63)
        wedge = block(*sorted((0,.32*s)),20.32,20.68,-.86,.86)
        v = wedge.vertices
        seam = abs(v[:,0])<1e-8
        v[seam,0] = .24*v[seam,2]
        yield 'amber' if s<0 else 'red',wedge


def rake(a,b,h,t,z,w):
    m = block(*sorted((a,b)),h,h+t,z,z+w)
    m.vertices[:,1] -= .9*abs(m.vertices[:,0])
    return m


def arm():
    for z in range(10,35,4):
        yield from place(suspension(),0,z)
        yield 'strainer',block(-3.62,3.62,25.48,26.2,z-.35,z+.35)
        for s in SIGNS:
            yield 'principal',rake(0,s*10,30,.55,z-.4,.8)
            yield 'brace',brace(s*4.38,21,z,s*2.81,2.529)
            for x in ((s*6,) if z==10 and s<0 else (s*6,s*10)):
                yield 'post',block(x-.32,x+.32,.5,20,z-.32,z+.32)
                yield 'ishi',block(x-.6,x+.6,0,.5,z-.6,z+.6)
    for s in SIGNS:
        for i in range(11):
            yield 'purlin',rake(i*s,(i+.32)*s,30.55,.3,10,25)
        for i in range(33):
            for j in range(100):
                yield 'kawara',rake(i*s/3,(i+1)*s/3,30.85,.14,10+j/4,.25)
        for bay in range(6):
            z = 10+4*bay
            for level in range(5):
                h = level*4
                yield 'plaster',block(10*s-.11,10*s+.11,h,h+4,z+.32,z+3.68)
                yield 'belt',block(10*s-.34,10*s+.34,h,h+.29,z+.32,z+3.68)
                for d in (.74,2.18):
                    yield 'glass',block(10*s-.16,10*s+.16,h+.8,h+3.45,z+d,z+d+1.08)
                    for f in (0,.54,1.08):
                        yield 'sill',block(10*s-.22,10*s+.22,h+.8,h+3.45,z+d+f-.04,z+d+f+.04)
                if not level:
                    continue
                for x in (6.44*s,9.56*s):
                    yield "ledger",block(x-.12,x+.12,h-.84,h-.52,z,z+4)
                for i in range(14):
                    a = 5.42+i*.28
                    yield 'board',block(*sorted((s*a,s*(a+.28))),h-.19,h,z,z+4)
                for d in (.55,2,3.45):
                    yield 'joist',block(*sorted((s*5.42,s*9.89)),h-.52,h-.19,z+d-.11,z+d+.11)
                for b in (0,1.24):
                    yield 'gold',block(5.45*s-.13,5.45*s+.13,h+b,h+b+.14,z,z+4)
                for i in range(4):
                    c = z+i+.5
                    yield ('blue','wine')[(bay+i+level)%2],block(5.45*s-.08,5.45*s+.08,h+.14,h+1.24,c-.5,c+.5)
                    for j in range(7):
                        r = .36-.084*abs(j-3)
                        yield 'gold',block(5.34*s-.03,5.34*s+.03,h+.69-r,h+.69+r,c+j*.09-.31,c+j*.09-.23)
            for row in range(3):
                x = s*(2+row*1.25)
                yield 'bench',block(x-.45,x+.45,0,.55,z+.18,z+3.82)
    yield 'ridge',block(-.18,.18,30.92,31.38,10,35)
    for i in range(-20,20):
        x = i*.5
        yield 'plaster',block(x,x+.5,5 if abs(x+.25)<2 else 0,30-.9*max(abs(x),abs(x+.5)),34.4,34.6)
        if i%4==0:
            yield 'belt',block(x-.12,x+.12,0,30-.9*abs(x),34.6,34.85)
    for h in range(5,29,4):
        w = min(10,(30-h)/.9)
        yield 'belt',block(-w,w,h,h+.28,34.6,34.88)
        for i in range(-8,9,2):
            if abs(i+1)+.65<w-4:
                yield 'glass',block(i+.35,i+1.65,h+.55,h+3.46,34.6,34.65)
                yield 'gold',block(i+.95,i+1.05,h+.55,h+3.46,34.65,34.71)


def crossing():
    # One face of the two flared spires; mitre each copper course to the hips.
    for radius,h,rise in [(11,35,8),(4,47,12)]:
        for i in range(32):
            for j in range(12):
                m = block(j/6-1,(j+1)/6-1,0,.19,i/32,(i+1)/32)
                x,y,z = m.vertices.T
                y += h+rise*(.55*z+.45*z**2)
                z[:] = radius*(1-z)+.15*z
                x *= z
                m.invert()
                yield 'copper',m
    for w,h in [(10,31),(3,43)]:
        yield 'belt',block(-w,w,h,h+.4,w-.4,w)
        yield 'gold',block(-w,w,h+3.6,h+4,w-.4,w)
        for i in range(-w,w):
            yield 'louvre',block(i,i+.18,h+.4,h+3.6,w-.4,w)
    for x in range(-8,9,2):
        m = brace(x,35,9.7,-x*.72,8)
        m.vertices[:,2] -= .86*(m.vertices[:,1]-35)
        yield 'fan',m
    yield 'beam',block(-9.6,9.6,30,30.5,8.54,9.46)
    for x in range(-9,10,2):
        yield 'mast',block(x-.25,x+.25,30,31,9.5,10)


def members():
    yield 'ground',block(-37,37,-.6,0,-37,37)
    for turn in range(4):
        yield from place(arm(),0,0,turn)
        yield from place(crossing(),0,0,turn)
    for s in SIGNS:
        for t in SIGNS:
            yield 'mast',block(9*s-.46,9*s+.46,0,31,9*t-.46,9*t+.46)
            yield 'mast',block(2.7*s-.25,2.7*s+.25,34.5,43,2.7*t-.25,2.7*t+.25)
    yield 'beam',block(-3,3,46.6,47,-.24,.24)
    yield 'gold',block(-.18,.18,47,62,-.18,.18)
    yield 'gold',block(-1.3,1.3,60.6,60.9,-.16,.16)
