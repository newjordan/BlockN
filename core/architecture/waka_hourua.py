"""Aotearoa voyaging forum. Imagined double-canoe canopy, not a reconstruction.
Y up, metres. Closed square lashings stand for spliced flat fibre bundles.
"""
from .garan import place
from .kigumi import block
from .woolhall import cut_stock
from .akita import rod


def crossing():
    """One four-metre run of each wale. Alternate top and bottom returns
    form a single continuous loop around both timbers at each radius.
    """
    long = [-2,-.32,.32,2]
    short = long[1:3]
    yield 'wale',cut_stock(short,[-.5,-.16,0,.16],long,lambda i,j,k: k!=1 or j<2)
    yield 'boom',cut_stock(long,[-.16,0,.16,.5],short,lambda i,j,k: i!=1 or j>0)
    for r in (.32,.42,.52):
        a = [-r-.08,-r,r,r+.08]
        yield 'flax',cut_stock(a,[-.56,-.5,.5,.56],a,
                              lambda i,j,k: (i!=1 or j==0) and (k!=1 or j==2))


def skin(u,v,a,b,offset,depth):
    m = block(u,v,offset,offset+depth,a,b)
    x,y,z = m.vertices.T
    t = z/48
    y += 10+13*(1-x*x)+14*t**6
    x *= 10-9*t**4
    return m


def hull():
    for j in range(-96,96):
        a = j/2
        for i in range(-20,20):
            role = 'lip' if i in (-20,19,-1,0) else 'thatch'
            yield role,skin(i/20,(i+1)/20,a,a+.5,.42,.16)
            if not j%8:
                yield 'rib',skin(i/20,(i+1)/20,a,a+.32,0,.42)
        for i in range(-10,11,2):
            yield 'stringer',skin(i/10-.014,i/10+.014,a,a+.5,-.23,.23)
    for z in range(-44,45,4):
        t = z/48
        w,h = 10-9*t**4,10+14*t**6
        yield 'tie',block(-w,w,h-.5,h,z-.23,z+.23)
        yield 'king',block(-.23,.23,h,h+12.77,z-.22,z+.22)
        for s in (-1,1):
            x = s*(w-1)
            yield 'post',block(x-.32,x+.32,0,h-.5,z-.32,z+.32)
            yield 'strut',rod((x,h,z),(s*w*.5,h+9.55,z),.19)
            for k in range(5):
                y = h-2.6+.32*k
                yield 'band',block(x-.36,x+.36,y,y+.14,z-.36,z+.36)
            if z<44:
                end = s*(9-9*((z+4)/48)**4)
                for y in (.32,1.6):
                    yield 'rail',rod((x,y,z),(end,y,z+4),.1)
                for k in range(1,12):
                    p = x+(end-x)*k/12
                    yield 'pale',block(p-.06,p+.06,.32,1.6,z+k/3-.06,z+k/3+.06)
    for s in (-1,1):
        yield 'stem',rod((0,0,s*46),(0,41,s*48.3),.42)
        for k in range(6):
            y = 36+k*.8
            yield 'crest',rod((0,y,s*48),(0,y+1,s*(51-k*.35)),.17)


def forum():
    for s in (-1,1):
        yield from place(hull(),13*s,0)
    for z in range(-44,45,4):
        yield 'link',block(-3,3,8.84,9.5,z-.32,z+.32)
        for s in (-1,1):
            for role,m in crossing():
                yield role,m.apply_translation([5*s,9,z])
            yield 'link',block(*sorted((7*s,13*s)),8.84,9.5,z-.32,z+.32)
            yield 'pier',block(5*s-.29,5*s+.29,0,8.5,z+.82,z+1.4)
            if z:
                yield 'prop',block(13*s-.22,13*s+.22,9.5,9.5+14*(z/48)**6,z-.2,z+.2)
        for k in range(8):
            yield 'board',block(-24,24,-.24,0,z-2+k/2,z-1.5+k/2)
        for x in range(-22,23,4):
            yield 'pile',block(x-.26,x+.26,-3,-.74,z-.26,z+.26)
            yield 'joist',block(x-.21,x+.21,-.74,-.24,z-2,z+2)
    for s in (-1,1):
        for j in range(15):
            yield 'tread',block(-10,10,-3,-.2*j,*sorted((s*(46+j*.4),s*(46.4+j*.4))))


def members():
    yield 'lagoon',block(-72,72,-4,-3,-58,58)
    yield from forum()
    for s in (-1,1):
        for t in (-1,1):
            for role,m in place(forum(),46*s,28*t,scale=.53):
                if role in ("pile","tread"):
                    m.vertices[m.vertices[:,1]<-1.58,1] = -3
                yield role,m
        yield 'bridge',block(*sorted((24*s,34*s)),-.5,0,-7,7)
