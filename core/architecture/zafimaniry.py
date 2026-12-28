"""Zafimaniry-inspired carved timber acropolis. Speculative ceremonial scale, Y up."""
from .kigumi import block
from .kelantan import slope
from .woolhall import cut_stock


def corner(h):
    """Slide two independent full-height I splines down the post before capping."""
    p = [-.4,-.14,-.07,.07,.14,.22,.31,.4]
    def slot(i,k):
        return i==5 and 1<=k<=3 or i==6 and k==2
    yield 'heart',cut_stock(p,[0,h],p,lambda i,j,k:not (slot(i,k) or slot(k,i)))
    for swap in (False,True):
        spline = cut_stock([.22,.31,.49,.58],[0,h],p[1:5],lambda i,j,k:i!=1 or k==1)
        leaf = cut_stock([.4,.49,.58,1.2],[0,h],[-.2,*p[1:5],.2],
                         lambda i,j,k:not (i==0 and k==2 or i==1 and 1<=k<=3))
        for role,m in [('spline',spline),('leaf',leaf)]:
            if swap:
                m.vertices[:] = m.vertices[:,::-1].copy()
                m.invert()
            yield role,m


def carving(h):
    # Chip cut a four-sided recess into each register of the plank face.
    grid = [-.4,-.32,0,.32,.4]
    ys = [0]
    for i in range(h):
        ys.extend([i+.12,i+.5,i+.88,i+1])
    m = cut_stock(grid,ys,[-.2,.2],lambda *args:True)
    x,y,z = m.vertices.T
    z[(x==0)&(y%1==.5)&(z<0)] += .14
    return m


def hall(w,d,h):
    for s in (-1,1):
        for t in (-1,1):
            for role,m in corner(h):
                yield role,m.apply_scale([-s,1,-t]).apply_translation([s*w,0,t*d])
    for side,r,depth in [(False,w,d),(True,d,w)]:
        for sign in (-1,1):
            def face(m):
                m.apply_scale([1,1,-sign]).apply_translation([0,0,sign*depth])
                if side:
                    m.vertices[:] = m.vertices[:,::-1].copy()
                    m.invert()
                return m
            for j in range(-round((r-1.2)/.8),round((r-1.2)/.8)):
                x = .8*j+.4
                base = 4 if not side and sign<0 and abs(x)<1.6 else 0
                if side and abs(x)<2:
                    yield 'sill',face(block(x-.4,x+.4,0,1.2,-.2,.2))
                    for u in (-.26,0,.26):
                        yield 'renji',face(block(x+u-.05,x+u+.05,1.2,3.6,-.1,.1))
                    base = 4
                    yield 'sill',face(block(x-.4,x+.4,3.6,4,-.2,.2))
                yield 'plank',face(carving(h-base).apply_translation([x,base,0]))
                for y in range(base,h):
                    for a in (-1,1):
                        for b in (-1,1):
                            yield 'inlay',face(slope(x,x+.32*a,y+.47+.38*b,y+.47,-.24,.04,.06))
            yield 'cap',face(block(-r-.4,r+.4,h,h+.36,-.4,.4))
    # Processional aisle, braced inner colonnades and stepped audience seat.
    for s in (-1,1):
        x = s*w*.54
        for z in range(-4,5,2):
            yield 'mast',block(x-.24,x+.24,0,h-.12,z-.24,z+.24)
            for j in range(3):
                r = .34+.13*j
                yield 'collar',block(x-r,x+r,h-.84+.24*j,h-.6+.24*j,z-r,z+r)
            for t in (-1,1):
                yield 'brace',slope(x+t*.24,x+t*1.8,h-2.1,h+.08,z-.14,.28,.28)
        yield 'beam',block(x-.28,x+.28,h-.12,h+.36,-5.7,5.7)
    for j in range(5):
        r = .46*w-j*.25
        yield 'dais',block(-r,r,j*.2,j*.2+.2,.36*j,5.5)
    for j in range(-12,13):
        x = .15*j
        yield 'sun',block(x-.065,x+.065,1,5.4-.014*j*j,5,5.2)
    yield 'seat',block(-1.35,1.35,1,1.68,3.7,5)
    peak = h+.72+1.55*w
    yield 'ridge',block(-.26,.26,peak-.62,peak,-d-2,d+2)
    for z in range(-d,d+1,2):
        yield 'joist',block(-w-.5,w+.5,-.52,-.16,z-.21,z+.21)
        for x in (-w,0,w):
            yield 'stilt',block(x-.3,x+.3,-2,-.52,z-.3,z+.3)
        yield 'tie',block(-w,w,h+.36,h+.72,z-.18,z+.18)
        yield 'king',block(-.18,.18,h+.72,peak-.62,z-.18,z+.18)
        for s in (-1,1):
            yield 'rafter',slope(0,s*(w+1),peak-.36,h-1.19,z-.17,.34,.36)
            if abs(z)==d:
                for i in range(2*w):
                    x = s*(i+.5)/2
                    yield 'gable',block(x-.23,x+.23,h+.72,peak-1.55*abs(x),z-.1,z+.1)
                yield 'horn',slope(-2*s,(w+1)*s,peak+3.1,h-.83,z+z/d*1.64-.14,.28,.32)
    for i in range(4*w+4):
        x = -w-1+i*.5
        yield 'board',block(x,x+.5,-.16,0,-d-1,d+1)
    for s in (-1,1):
        for j in range(4*d+6):
            z = -d-1.5+j*.5
            for i in range(3*w+3):
                a,b = i/3,(i+1)/3
                yield 'thatch',slope(a*s,b*s,peak-1.55*a,peak-1.55*b,z,.5,.32+.03*(j%3))
    for i in range(10):
        yield 'tread',block(-1.8,1.8,-2,-1.8+i*.2,-d-4+i*.3,-d-3.7+i*.3)


def members():
    for n in range(4):
        yield 'ishi',block(-39+n,39-n,n*3-1,n*3,-39+18*n,36)
        if n:
            for j in range(15):
                z = -39+18*n-6+j*.4
                yield 'approach',block(-4,4,3*n-3,3*n-2.8+j*.2,z,z+.4)
    for x,y,z,w,d,h in [(0,11,25,10,6,12),(-22,8,7,6,6,8),(22,8,7,6,6,8),
                        (-19,5,-11,6,6,6),(19,5,-11,6,6,6)]:
        for role,m in hall(w,d,h):
            yield role,m.apply_translation([x,y,z])
