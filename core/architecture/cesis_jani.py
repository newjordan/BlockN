"""Cēsis Jāņi — imagined Latvian midsummer song courts, metres, Y up."""
from math import pi, tan, cos, sin
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import cut_stock

STEP = pi/12
T = tan(STEP/2)


def saddle(r=12, slope=.072):
    """Tangential plate, two blind toes, opposed radial keys in one driftway."""
    x = [-1,-.38,-.14,.14,.38,1]
    y = [0,.12,.32,.6,.9]
    z = [-.8,-.6,-.24,.24,.6,.8]

    def toe(i,j,k):
        return j>0 and 1<=i<=3 and k in (1,3)

    sill = cut_stock(x,y,z,lambda i,j,k: not (toe(i,j,k) or (i==2 and j==2)))
    for p in sill.vertices:
        if abs(p[0])==1:
            p[0] *= T*(r+p[2])
    yield 'plate',sill
    yield 'fork',cut_stock([-.5,*x[1:-1],.5],[*y,1.6],z,
                           lambda i,j,k: j==4 or (toe(i,j,k) and not (i==2 and j==2)))
    for role,a,b in [('draw',.32,.46),('return',.46,.6)]:
        m = block(-.14,.14,a,b,-1.16,1.16)
        for p in m.vertices:
            if p[1]==.46:
                p[1] += slope*p[2]
        yield role,m


def plank(a,b,u,v,h,d):
    m = block(u,v,0,d,a,b)
    for p in m.vertices:
        p[0] *= T*p[2]
        p[1] += h(p[2]) if callable(h) else h
    return m


def braid(a,b,phase,h):
    """Rectangular section swept on a torus; cyclic strand permutation per bay."""
    m = block(a,b,-.32,.32,-.32,.32)
    for p in m.vertices:
        t,y,z = p
        w = 8*t+phase
        r = 6+sin(w)+z
        p[:] = r*sin(t),h-cos(w)+y,r*cos(t)
    return m


def bay(n, side=0):
    h = 8+2*n
    rise = 12+5*n
    def arch(r):
        return h+1.6+rise*(1-(min(5,max(0,r-6.5))/5)**2)
    yield 'ishi',plank(.01,14,-1,1,-1,.65)
    for j in range(28):
        yield 'board',plank(.01+.49*j,.50+.49*j,-1,1,-.35,.35)
    for j in range(7):
        r = 5+.86*j
        yield 'riser',plank(r,r+.86,-.94,.94,0,.24+.33*j)
        for k in range(4):
            yield 'bench',plank(r+.38,r+.82,-.9+.46*k,-.48+.46*k,.24+.33*j,.39)
    for s in (-1,1):
        x = .97*s
        yield 'ishi',block(x-.48,x+.48,0,.58,11.5,12.5)
        yield 'oak',block(x-.31,x+.31,.58,h,11.64,12.36)
        for k in range(8):
            yield 'red' if k%2 else 'gold',block(x-.34,x+.34,h-2+.2*k,h-1.84+.2*k,11.6,12.4)
    for role,m in saddle():
        yield role,m.apply_translation((0,h,12))
    for j in range(12):
        r = 6+.5*j
        yield 'birch',plank(r,r+.5,-.3,.3,arch,.64)
        if j>=5:
            yield 'purlin',plank(r,r+.5,-1,1,lambda z:arch(z)+.64,.18)
            for k in range(-10,10):
                color = 'gold' if j==11 else 'red' if (k+j)%6==0 else 'green'
                yield color,plank(r,r+.5,k/10,(k+1)/10,lambda z:arch(z)+.82,.12)
    top = arch(6)+.64
    yield 'cap',plank(4.4,6.45,-1,1,top,.45)
    for i in range(3):
        for j in range(-8,8):
            yield ('gold','red','leaf')[(i-side)%3],braid(STEP*j/16,STEP*(j+1)/16,i*8*STEP,top+1.77)
    # Open sunburst spire rising inside the braided oculus.
    def cone(z):
        return top+.8+max(0,4.03-z)*(1.5+.45*n)
    for j in range(10):
        z = .25+.42*j
        yield 'oak',plank(z,z+.42,-.24,.24,lambda r:cone(r)-.35,.35)
        for k in range(-4,4):
            yield 'gold' if k==-4 else 'leaf',plank(z,z+.42,k/4,(k+1)/4,cone,.14)


def members():
    for i in range(-2,3):
        n = 2-abs(i)
        origin = (29*i,0,10*n)
        for side in range(24):
            spin = rotation_matrix(side*STEP,[0,1,0])
            for role,m in bay(n,side):
                if side in (0,6,12,18) and role in ('bench','riser'):
                    continue
                yield role,m.apply_transform(spin).apply_translation(origin)
        for j in range(5):
            yield 'tread',block(-1.6,1.6,-1,-.17*j,-14.44-.44*j,-14-.44*j).apply_translation(origin)
        yield 'dais',block(-3,3,0,.42,-3,3).apply_translation(origin)
