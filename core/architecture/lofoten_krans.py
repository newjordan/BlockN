"""Winter wreath: a speculative Norwegian stockfish harbour. Metres, Y up."""
from math import pi, sin, cos, tan
from .kigumi import block
from .woolhall import cut_stock
from .lofoten_hjell import catch


STEP = pi/16
R = 30


def shears(horn=5,w=.22):
    """Half-lap in the two grain coordinates u=x-.4y and v=x+.4y.

    Each leg surrenders half the rhombic crossing. A tapered diamond drift
    runs through both remaining webs. Only the free ends are plumb-cut.
    """
    if not .15 <= w <= .28:
        raise ValueError('drift half width')
    web = [-.65,-w,w,.65]
    def form(m):
        u,v,z = m.vertices.T.copy()
        for a in (u,v):
            a[abs(a)<.4] *= (1+.25*z[abs(a)<.4])
        y = (v-u)/.8
        x = (u+v)/2
        for a,b,s in ((u,v,-1),(v,u,1)):
            end = abs(a)>1
            y[end] = s*a[end]/.8
            x[end] = a[end]/2+b[end]
        m.vertices[:,0] = x
        m.vertices[:,1] = y
        return m
    for i,role in enumerate(('pine','heart')):
        long = [-24,*web,.8*horn] if i else [-.8*horn,*web,24]
        def retain(a,b,c):
            p,q = (b,a) if i else (a,b)
            return p in (0,4) or (c==i and (p,q)!=(2,1))
        yield role,form(cut_stock(*( (web,long) if i else (long,web) ),[-.5,0,.5],retain))
    yield 'drift',form(block(-w,w,-w,w,-.91,.91))


def sector(a,b,y,h):
    """Mitered annular plank centred on the sector bisector."""
    m = block(a,b,y,y+h,-1,1)
    m.vertices[:,2] *= m.vertices[:,0]*tan(STEP/2)
    return m


def bay(i):
    for role,m in shears(6+3*cos(i*STEP*4)):
        yield role,m.apply_translation([R,30,0])
    for r in range(18,43,6):
        yield 'pile',block(r-.58,r+.58,-6,-1, -.58,.58)
    yield 'sill',block(16,44,-1,-.25,-.54,.54)
    yield 'tie',block(19,41,5.7,6.2,-1,-.5)
    for s in (-1,1):
        for k in range(5):
            # Red fork tips mark each windbreak.
            y = 30+6+3*cos(i*STEP*4)+k*.26
            x = R+s*((y-30)*.4+.12*k)
            yield 'red',block(x-.62+k*.09,x+.62-k*.09,y,y+.26,-.47,.47)


def span(i):
    seat = R*cos(STEP/2)
    yield "ridge",sector(seat-.25*cos(STEP/2),seat+.25*cos(STEP/2),32.25,.48)
    for j in range(112):
        yield 'board' if j%3 else 'amber',sector(16+j/4,16+(j+1)/4,-.25,.25)
    for r in range(18,43,6):
        yield 'girder',sector(r-.2,r+.2,-1.55,.55)
    for s in (-1,1):
        for j in range(11):
            y = 4+j*2.2+.48*(i%2)
            r = (R+s*((30-y)*.4+.81))*cos(STEP/2)
            yield 'spar',sector(r-.16,r+.16,y-.12,.24)
            n = int(2*r*tan(STEP/2)/.76)-1
            for k in range(n):
                yield from catch(r,y,(k-(n-1)/2)*.76)


def members():
    yield 'fjord',block(-53,53,-6,-5,-53,53)
    for i in range(32):
        # A break to the south leaves a navigable channel into the basin.
        if i==24:
            continue
        for stock,angle in ((bay(i),i*STEP),(span(i),(i+.5)*STEP)):
            if i==23 and angle>i*STEP:
                continue
            c,s = cos(angle),sin(angle)
            for role,m in stock:
                x,_,z = m.vertices.T.copy()
                m.vertices[:,0] = c*x-s*z
                m.vertices[:,2] = s*x+c*z
                yield role,m
