"""Awan: interpretive Terengganu river durbar, five stilt courts. Metres, Y up."""
from .woolhall import block, cut_stock
from .petajavesi_crib import turn


def shoe(w=.24):
    """Two shouldered tongues descend through the shoe, pinned across both cheeks."""
    if not .18 <= w <= .32:
        raise ValueError('tongue half-width')
    xs = [-2.7]+[c+d for c in (-1.8,1.8) for d in (-.45,-w,-.09,.09,w,.45)]+[2.7]
    ys = [5,5.17,5.35,5.5,5.8,6.08]
    zs = [-.35,-.21,-.14,.14,.21,.35]
    def retain(i,j,k,panel):
        t = i%6
        if j==4:
            return panel and 1<=k<=3
        if j==1 and t==3:
            return False
        tongue = (1<=t<=5 and 1<=k<=3) if j==3 else (2<=t<=4 and k==2)
        return panel==tongue
    for panel,role in enumerate(('shoe','merbau')):
        yield role,cut_stock(xs,ys,zs,lambda i,j,k:retain(i,j,k,panel))
    for c in (-1.8,1.8):
        yield 'pin',block(c-.09,c+.09,5.17,5.35,-.51,.51)


def screen():
    yield from shoe()
    for i in range(-4,5):
        x = .6*i
        yield 'panel',block(x-.29,x+.29,6.08,7.2,-.09,.09)
        yield 'gold',block(x-.06,x+.06,6.3,7,-.13,-.09)
    for y in (7.2,9.1,11.0):
        yield 'rail',block(-2.7,2.7,y,y+.1,-.18,.18)
    # Two openwork registers: opposing chevrons in separate face planes.
    for i in range(-4,5):
        for s in (-1,1):
            for y in (7.3,9.2):
                for j in (0,1):
                    m = block(-.05,.05,0,.9,min(0,s*.1),max(0,s*.1))
                    m.vertices[:,0] += s*.5*(m.vertices[:,1]/.9 if not j else 1-m.vertices[:,1]/.9)
                    yield 'lace',m.apply_translation((i*.56,y+.9*j,0))
    yield 'frieze',block(-2.7,2.7,11.1,11.5,-.19,.19)


def pitch(r,b,y,h):
    """One hip quadrant; radial cuts share stations even across the pitch break."""
    def strip(u,v,a,d,lo,hi):
        m = block(u,v,lo,hi,a,d)
        x,t,z = m.vertices.T
        x[:] *= z
        t[:] += y+h*(r-z)/(r-b)
        return m
    for i in range(-20,20):
        for j in range(10):
            a = b+j*(r-b)/10
            yield ('belian','ash','tar','belian')[(i+j//2)%4],strip(i/20,(i+1)/20,a,a+(r-b)/10,0,.2)
    for i in range(-10,10):
        yield 'rib',strip(i/10,(i+.32)/10,b,r,-.38,0)
    yield 'gold',strip(-1,1,r-.24,r,-.55,-.38)
    for i in range(-20,20):
        yield 'drop',strip((i+.2)/20,(i+.8)/20,r-.18,r,-1.04,-.55)


def court(n):
    for x in range(-n,n+1,6):
        for z in range(-n,n+1,6):
            yield 'pile',block(x-.38,x+.38,-1,4.3,z-.38,z+.38)
            top = {18:11.5,12:18.5 if n==18 else 11.5,6:25.5 if n==18 else 18.5,0:34 if n==18 else 27}[max(abs(x),abs(z))]
            yield 'post',block(x-.3,x+.3,5,top,z-.3,z+.3)
        yield 'girder',block(x-.35,x+.35,4.3,4.8,-n-.4,n+.4)
    for i in range(-5*n-2,5*n+2):
        yield 'floor',block(-n-.4,n+.4,4.8,5,i*.2,i*.2+.197)
    panel = list(screen())
    for x in range(-n+3,n,6):
        if abs(x)==3:
            continue
        for role,m in panel:
            yield role,m.copy().apply_translation((x,0,-n))
    for k,a in enumerate(range(n,0,-6)):
        y = 11.5+7*k
        yield 'beam',block(-a,a,y,y+.6,-a-.28,-a+.28)
        yield "curb",block(-a,a,y+.6,y+2.32,-a,-a+.32)
        if k:
            for i in range(-a,a):
                yield 'amber',block(i,i+.94,y-2,y,-a-.1,-a+.1)
        yield from pitch(a+3,a, y+1.5,1.2)
        yield from pitch(a,a-6 if a>6 else .35,y+2.7,4 if a>6 else 6)


def members():
    yield 'water',block(-65,65,-1.4,-1,-65,65)
    for n in (18,12):
        stock = list(court(n))
        # Rotate only the facade and roof; the pile grid is already complete.
        for x,z in ([(0,0)] if n==18 else [(i,j) for i in (-36,36) for j in (-36,36)]):
            for role,m in stock:
                for q in (range(1) if role in ('post','pile','girder','floor') else range(4)):
                    yield role,next(turn([(role,m.copy())],2*q))[1].apply_translation((x,0,z))
            h = 34.2 if n==18 else 27.2
            for j in range(9):
                d = .52-.05*j
                yield 'gold',block(x-d,x+d,h+j*.38,h+(j+1)*.38,z-d,z+d)
    for q in range(4):
        yield from turn(landing(),2*q)


def landing():
    for i in range(-92,200):
        yield 'walk',block(i*.2,i*.2+.2,4.8,5,-23.6,-18.4)
    for x in range(-18,40,3):
        for z in (-23,-19):
            yield 'pile',block(x-.22,x+.22,-1,4.4,z-.22,z+.22)
        yield 'joist',block(x-.2,x+.2,4.4,4.8,-23.6,-18.4)
    for i in range(30):
        y = 5-.19*i
        z = -23.6-.38*i
        yield 'tread',block(-4,4,y-.19,y,z-.38,z)
        for x in (-3,3):
            yield 'leg',block(x-.16,x+.16,-1,y-.19,z-.35,z-.03)
