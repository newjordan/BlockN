"""Aalto — speculative Finnish lake opera. X points from fly wall to stalls."""
from math import cos, pi
from .woolhall import block, cut_stock
from .clwyd_canu import stave, turn


def shoe(t=.13):
    """Hanging tenon below sill. Diverging tusks bear against its soffit."""
    if not .08 <= t <= .18:
        raise ValueError('tusk taper')
    x = [0,.5,.8,1.2,1.8,2.2,2.5,3]
    z = [-.82,-.38,.38,.82]
    yield 'sill',cut_stock(x,[5,6],z,lambda i,j,k:k!=1 or i in (0,6))
    def bevel(m):
        for p in m.vertices:
            if abs(p[1]-4.6)<1e-7:
                p[1] += (1 if p[0]<1.5 else -1)*t*p[2]
        return m
    yield 'heel',bevel(cut_stock(x,[4.22,4.6,5,6,7,8,9],z,lambda i,j,k:
        j>=3 or (k==1 and 0<i<6 and not(j==1 and i in (2,4)))))
    for i,r in [(2,'ash'),(4,'rowan')]:
        yield r,bevel(block(x[i],x[i+1],4.6,5,-1.18,1.18))


def level(x,z,top=True):
    u = (x-3)/27
    centre = 2*round(z/2)
    wave = cos((centre if abs(z-centre)<.351 else z)*pi/12)
    return 6+(16+6*wave)*(2*u-u*u)+(3+5*u*(1-u) if top else 0)


def shell(x,a,b,h,d,top=True,station=None):
    m = block(x,x+1,h,h+d,a,b)
    for p in m.vertices:
        p[1] += level(p[0],p[2] if station is None else station,top)
    return m


def frame(z):
    yield from shoe()
    for a in (0,2.5):
        yield 'pier',block(a,a+.5,1,5,-.75,.75)
    for x in range(3,30):
        yield 'bow',shell(x,-.35,.35,-.52,.52,True,z)
        yield 'spring',shell(x,-.35,.35,0,.5,False,z)
    # Three rays per bay, splayed between stations on the two curved chords.
    for x in range(3,30,3):
        for i in range(3):
            m = block(0,.21,0,1,-.22,.22)
            for p in m.vertices:
                high = bool(p[1])
                a = x+(i+.38 if high else 1.08+.31*i)
                b = int(a)
                f = a+p[0]-b
                p[0] += a
                p[1] = ((1-f)*level(b,z,high)+f*level(b+1,z,high)
                        +(-.52 if high else .5))
            yield 'ray',m


def members():
    yield 'lake',block(-8,83,-.6,0,-54,54)
    for j in range(128):
        yield 'board',block(j/4-1,j/4-.75,0,1,-37,37)
    for z in range(-36,37,2):
        for role,m in frame(z):
            yield role,m.apply_translation([0,0,z])
        if z==36:
            break
        for x in range(3,30):
            for j in range(8):
                edges = [0,.35,.56,.78,1,1.22,1.44,1.65,2]
                a = z+edges[j]
                role = 'gold' if x==29 else ('jade','pine')[(j//2+x//6)%2]
                yield role,shell(x,a,z+edges[j+1],0,.18,station=z if j==0 else z+2 if j==7 else None)
        for j in range(6):
            yield 'pipe',block(-.35,0,1,8+j*.77,z+.83+j*.33,z+1.13+j*.33)
    for i in range(-9,10):
        apron = stave(8,15,0,1)
        turn(apron,i)
        for p in apron.vertices:
            if p[0]**2+p[2]**2<100:
                p[2] *= 7/p[0]
                p[0] = 7
        yield "apron",apron.apply_translation([24,0,0])
        for j in range(32):
            h = 1+.36*j
            for k in range(8):
                a,b = k/4-1,k/4-.75
                r = 15+j
                if i%4==0:
                    for t in (0,.5):
                        yield 'tread',turn(stave(r+t,r+t+.5,0,h+.36*t,a,b),i).apply_translation([24,0,0])
                else:
                    for role,m in [('tier',stave(r,r+1,0,h,a,b)),
                                   ('seat',stave(r+.44,r+.95,h,.4,a,b)),
                                   ('back',stave(r+.86,r+.95,h+.4,.47,a,b))]:
                        yield role,turn(m,i).apply_translation([24,0,0])
