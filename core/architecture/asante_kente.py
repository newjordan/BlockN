"""Asante-inspired durbar court. Invented splayed ridge locks, metres Y up."""
from .garan import place, slope
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def ridge_lock():
    """Opposed drifts through a housed lap. Shear only the two bore strips."""
    x = [-.72,-.38,-.22,.22,.38,.72]
    h = [0,.15,.31,.5,.69,.85,1]
    def clear(i,j):
        return (i,j) not in ((1,1),(3,4))
    def splay(m):
        for v in m.vertices:
            if .21<abs(v[0])<.39:
                v[0] += (.18 if v[0]>0 else -.18)*v[2]
        return m
    yield 'fork',splay(cut_stock(x,[-6.2,*h],[-.63,-.3,.3,.63],
        lambda i,j,k: not j or (k!=1 and clear(i,j-1))))
    yield 'heel',splay(cut_stock([-2,*x],h,[-.3,.3],
        lambda i,j,k: not i or j<3 and clear(i-1,j)))
    yield 'tongue',splay(cut_stock([*x,2],h,[-.3,.3],
        lambda i,j,k: i==5 or j>=3 and clear(i,j)))
    for c,y in ((-.3,.15),(.3,.69)):
        yield 'drift',splay(block(c-.08,c+.08,y,y+.16,-.86,.86))


def screen(x,z):
    """Openwork lozenges with recessed cross-shaped bosses."""
    for y in (2,4.2,6.4):
        yield 'rail',block(x-1.68,x+1.68,y,y+.2,z-.15,z+.15)
    for y in (3.2,5.4):
        for i in range(3):
            u = x+1.12*(i-1)
            for s in (-1,1):
                for t in (-1,1):
                    yield 'ivory',timber([u+s*.56,y,z],[u,y+t,z],.078)
            yield 'ochre',block(u-.1,u+.1,y-.75,y+.75,z-.09,z+.09)
            yield 'brass',block(u-.34,u+.34,y-.1,y+.1,z-.16,z-.09)


def hall(n,eave):
    end = n*4
    peak = eave+7.2
    lock = list(ridge_lock())
    yield 'earth',block(-end-2,end+2,0,1.8,-8,8)
    for x in range(-end,end+1,4):
        for role,m in lock:
            yield role,m.copy().apply_translation([x,peak-1,0])
        yield 'tie',block(x-.31,x+.31,eave-.55,eave,-8,8)
        for s in (-1,1):
            z = s*7
            yield 'post',block(x-.32,x+.32,2,eave-.55,z-.32,z+.32)
            yield 'brace',timber([x,eave,z],[x,peak-2,0],.16)
            for j in range(6):
                y = eave-2.5+j*.28
                yield ('brass' if j%2 else 'ebony'),block(x-.37,x+.37,y,y+.18,z-.37,z+.37)
            if x<end and (s>0 or abs(x+2)>6):
                yield from screen(x+2,z)
            yield 'plate',block(x-2,x+2,eave,eave+.27,z-.16,z+.16)
        for j in range(16):
            u = x-2+j*.25
            yield 'deck',block(u,u+.248,1.8,2,-8,8)
        if abs(x)==end:
            for i in range(-27,28):
                z = i*.25
                yield 'clay',block(x-.12,x+.12,2,eave,z-.125,z+.125)
                yield ('ivory' if i%4 else 'ochre'),block(x-.13,x+.13,eave,peak-abs(z)*.99-.3,z-.125,z+.125)
    for s in (-1,1):
        def bed(x,z):
            return peak-abs(z)*.99
        for i in range(-4*end-8,4*end+8):
            u = i*.25
            for j in range(10):
                a,b = sorted((j*s,(j+1)*s))
                if i%4==0:
                    yield slope('rafter',u,u+.17,a,b,bed,.25)
                yield slope(('straw','reed','reed','hay','reed')[(i*7+j*j)%5],u,u+.25,a,b,
                            lambda x,z:bed(x,z)+.25,.42+.04*((i+j)%3))
        for j in range(10):
            z = s*(j+.5)
            y = peak-abs(z)*.99
            yield 'batten',block(-end-2,end+2,y+.03,y+.24,z-.08,z+.08)
    yield 'cap',block(-end-2,end+2,peak+.67,peak+1.15,-.33,.33)


def dais():
    for j in range(16):
        yield 'step',block(-9,9,j*.2,(j+1)*.2,4+j*.35,16)
    for i in range(-18,18):
        for j in range(12):
            role = ('brass','ebony','ochre','ivory','jade','ochre')[(abs(i)+2*j+i//4)%6]
            yield role,block(i*.5,i*.5+.499,3.2,3.26,10+j*.5,10.499+j*.5)
    for x in range(-6,7,2):
        for s in (-1,1):
            yield 'ebony',block(x+s*.45-.08,x+s*.45+.08,3.26,3.94,12.6,13.4)
        yield 'brass',block(x-.76,x+.76,3.94,4.08,12.55,13.45)
    for j in range(6):
        yield 'step',block(-7,7,2,3.2-.2*j,16+j*.35,16.35+j*.35)


def members():
    yield 'laterite',block(-36,36,-.6,0,-32,36)
    yield from place(hall(7,11),0,24)
    yield from dais()
    for s in (-1,1):
        yield from place(hall(5,8),22*s,-9,3 if s>0 else 1)
        for j in range(10):
            a,b = sorted(((10+j*.4)*s,(10.4+j*.4)*s))
            yield 'step',block(a,b,0,.2*(j+1),-16,-2)
