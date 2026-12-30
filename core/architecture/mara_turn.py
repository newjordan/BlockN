"""Turnul vest — speculative Maramureș westwork, oak and split shingles. Y up, m."""
from .garan import place
from .hida import timber
from .kigumi import block
from .mara_choir import bell, roof
from .mara_stejar import nave
from .woolhall import cut_stock


LEVELS = (18,27,36)


def gallery(d=.12):
    """Five sliding tails trapped against withdrawal by square drop pins."""
    def splay(m):
        x,y,_ = m.vertices.T
        edge = (abs(abs(x)-.3)<1e-8) & (y==.46)
        x[edge] *= 1+d/.3
        return m

    xs = [-1,-.3,-.09,.09,.3,1]
    zs = [5,5.41,5.59,6]
    def keep(i,j,k):
        return not (j and 1<=i%5<=3 or i%5==2 and k==1)
    rail = cut_stock([a+b for a in range(-4,5,2) for b in xs[:-1]]+[5],
                     [0,.46,1],zs,keep)
    x,y,_ = rail.vertices.T
    for a in range(-4,5,2):
        edge = (abs(abs(x-a)-.3)<1e-8) & (y==.46)
        x[edge] += (x[edge]-a)*d/.3
    yield 'socket',rail
    for a in range(-4,5,2):
        arm = cut_stock(xs[1:-1],[.46,1],[4.6,*zs,8],lambda i,j,k:not(i==1 and k==2))
        yield 'tail',splay(arm).apply_translation([a,0,0])
        yield 'pin',block(a-.09,a+.09,-.25,1,5.41,5.59)


def face():
    for h in LEVELS:
        for role,m in gallery():
            yield role,m.apply_translation([0,h,0])
        for i in range(10):
            z = 5+i*.3
            deck = block(-1,1,h+1,h+1.2,z,z+.3)
            deck.vertices[:,0] *= deck.vertices[:,2]
            yield 'board',deck
        for i in range(-8,8):
            yield 'rail',block(i,i+1,h+2.65,h+2.86,7.6,7.94)
            for s in (-1,1):
                yield 'lattice',timber((i+.5-.47*s,h+1.2,7.77+s*.08),
                                       (i+.5+.47*s,h+2.65,7.77+s*.08),.065)
        for a in range(-4,5,2):
            yield 'knee',timber((a,h-2,5.5),(a,h+.46,7.7),.16)
            yield 'baluster',block(a-.15,a+.15,h+1.2,h+2.65,7.6,7.94)
        for s in (-1,1):
            yield 'dragon',timber((s*5.5,h,5.5),(s*7.75,h+.85,7.75),.17)
    for a in range(-5,6,2):
        x = a*1.1
        for lo,hi in [(0,18),(19,27),(28,36),(37,44)]:
            yield 'oak',block(x-.34,x+.34,lo,hi,5.16,5.84)
            if a<5:
                for s in (-1,1):
                    yield 'brace',timber((x+1.1+s*.94,hi-2,5.5),(x+1.1,hi,5.5),.13)
    for h in LEVELS:
        yield 'corner',block(-6,-5,h,h+1,5,6)
    yield 'tie',block(-6,5,44,44.6,5,6)
    for i in range(36):
        x = -5.4+i*.3
        for lo,hi in [(0,18),(19,27),(28,36)]:
            if lo==0 and abs(x+.15)<1.6:
                lo = 5
            yield 'clad',block(x,x+.295,lo,hi,5.84,6)


def pinnacle(y,h,w,n):
    yield from roof(y,h,w,.24,0,n)
    yield 'gold',block(-.11,.11,y+h,y+h+2.6,-.11,.11)
    yield 'gold',block(-.83,.83,y+h+1.6,y+h+1.82,-.1,.1)


def westwork():
    yield 'ishi',block(-7,7,-1,0,-7,7)
    for side in range(4):
        yield from place(face(),0,0,side)
    for x in (-3.7,3.7):
        yield 'mast',block(x-.3,x+.3,0,41.5,-.32,.32)
    for role,m in bell():
        yield role,m.apply_translation([0,42,0])
    for y in (22,31):
        yield from roof(y,3,8.8,6,0,8)
    yield from roof(44.6,4,8.8,4,0,11)
    yield from pinnacle(48.6,25,4,53)
    for side in range(4):
        x = 5.85 if side<2 else -5.85
        z = 5.85 if side%2 else -5.85
        yield "stool",block(x-.25,x+.25,44.6,46,z-.25,z+.25)
        yield "cap",block(x-1.65,x+1.65,46,46.14,z-1.65,z+1.65)
        yield from place(pinnacle(46.14,10,1.65,21),x,z)


def members():
    yield 'earth',block(-24,24,-2,-1,-39,33)
    yield from nave()
    yield from place(westwork(),0,-21)
    for i in range(5):
        yield 'tread',block(-3,3,-1,-i*.2,-28.6-i*.6,-28-i*.6)
