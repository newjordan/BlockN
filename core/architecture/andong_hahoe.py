"""Andong-inspired open-air mask theatre. Three rising pine crescents, metres Y up."""
from math import pi, tan, sqrt
from trimesh.transformations import rotation_matrix
from .woolhall import block, cut_stock

STEP = pi/32
T = tan(STEP/2)


def gongpo(level, flare=.03):
    """Half-lapped arms with a common square tapered draw plug, flush both ends."""
    if not 0 < flare <= .06:
        raise ValueError('plug flare')
    def taper(m):
        x,y,z = m.vertices.T
        for a in (x,z):
            inner = abs(a)==.08
            a[inner] *= 1+flare*y[inner]/(.08*.6)
        return m
    reach = 1.5+level*1.2
    core = [-.22,-.08,.08,.22]
    h = [0,.3,.6]
    yield 'outreach',taper(cut_stock([ -reach,*core,reach],h,core,
        lambda i,j,k: i in (0,4) or (j==0 and (i,k)!=(2,1))))
    yield 'crossarm',taper(cut_stock(core,h,[-.86,*core,.86],
        lambda i,j,k: k in (0,4) or (j==1 and (i,k)!=(1,2))))
    yield 'plug',taper(block(-.08,.08,0,.6,-.08,.08))


def arc(a,b,h,H,u=-1,v=1):
    m = block(a,b,h,H,u,v)
    x,y,z = m.vertices.T
    z *= x*T
    return m


def gallery(t,i):
    r = 19+10*t
    floor = t*6
    head = floor+7+.012*i*i
    yield 'ishi',arc(r-5,r+5,-1,floor)
    for j in range(10):
        a = r-5+j
        top = floor+.27*(j+1)
        if j in (4,5):
            continue
        yield 'board',arc(a,a+1,floor,top)
        if i%5:
            yield 'bench',arc(a+.55,a+.95,top,top+.43)
    yield 'base',block(r-.48,r+.48,floor,floor+2,-.48,.48)
    yield 'post',block(r-.32,r+.32,floor+2,head,-.32,.32)
    for l in range(3):
        y = head+l
        for role,m in gongpo(l):
            yield role,m.apply_translation((r,y,0))
        for s in (-1,0,1):
            a = r+s*(1.2+l*1.2)
            yield 'shoe',block(a-.24,a+.24,y+.6,y+1,-.21,.21)
    # Three continuous polygonal purlins; mitres also meet on the rising wings.
    def sweep(m):
        x,y,z = m.vertices.T
        y += .012*(-2*i*z/(2*T*x)+.25)
        return m
    for d in (-3.6,0,3.6):
        m = arc(r+d-.21,r+d+.21,head+3,head+3.5)
        x,y,z = m.vertices.T
        upper = y>head+3.2
        y[upper] += 2-.54*abs(x[upper]-r)+.012*(-i*z[upper]/(T*x[upper])+.25)
        yield 'beam',m
    def roof(m):
        m.vertices[:,1] += head+5.5-.54*abs(m.vertices[:,0]-r)
        return sweep(m)
    for j in range(5):
        u = -1+.4*j
        for s in (-1,1):
            a,b = sorted((r,r+4.9*s))
            yield 'rafter',roof(arc(a,b,0,.24,u+.1,u+.3))
            for k in range(10):
                a,b = sorted((r+k*.49*s,r+(k+1)*.49*s))
                yield 'kawara',roof(arc(a,b,.24,.42,u,u+.4))
                yield 'cap',roof(arc(a,b,.42,.51,u,u+.07))
    yield 'ridge',sweep(arc(r-.16,r+.16,head+5.92,head+6.5))


def mask():
    """Convex slat-built smiling face above the dance apron; open eye and mouth slots."""
    yield 'ishi',block(-12,12,-1,0,-12,9)
    for i in range(60):
        yield 'board',block(-12+i*.4,-11.6+i*.4,0,.6,-12,9)
    for i in range(-30,31):
        x = .3*i
        z = 2+.053*x*x
        half = 11*sqrt(1-(x/9.3)**2)
        a,b = 12-half,12+half
        yield 'post',block(x-.15,x+.15,.6,a,z,z+.6)
        gaps = []
        if abs(x)<5.5:
            gaps.append((5+.09*x*x,6.3+.06*x*x))
        if 1.5<abs(x)<6.6:
            eye = 14-.16*(abs(x)-4)**2
            gaps.append((eye,eye+1))
            yield 'ink',block(x-.15,x+.15,eye+2,eye+2.9,z-.4,z)
        for low,high in gaps:
            yield 'face',block(x-.15,x+.15,a,low,z,z+.6)
            a = high
        yield 'face',block(x-.15,x+.15,a,b,z,z+.6)
        if abs(x)<1.6:
            yield 'nose',block(x-.15,x+.15,9,15,z-3+abs(x),z)
        if 4<abs(x)<7:
            yield 'red',block(x-.15,x+.15,10,12,z-.2,z)


def members():
    yield from mask()
    for i in range(-16,17):
        turn = rotation_matrix(i*STEP-pi/2,[0,1,0])
        for t in range(3):
            for role,m in gallery(t,i):
                yield role,m.apply_transform(turn)
