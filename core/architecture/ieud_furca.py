"""Ieud Furca — imagined Maramureș pilgrim basilica, metres Y up.
Five open oak cages on a cruciform ridge; stationary bells.
"""
from .woolhall import cut_stock, block
from .garan import slope, place
from .hida import timber
from .mara_choir import bell, roof


TOWERS = [(0,0,34),(-30,0,24),(30,0,24),(0,-20,19),(0,20,19)]


def cage(flare=.074):
    """Drop paired flared fingers into blind housings above a continuous sill web."""
    if not .04 <= flare <= .1:
        raise ValueError('tail flare')
    def shape(m):
        for p in m.vertices:
            if abs(p[2])==4 and abs(abs(p[0])-3.6)<.46:
                centre = 3.6 if p[0]>0 else -3.6
                root = centre+(.29 if p[0]>centre else -.29)
                p[0] += flare if p[0]>root else -flare
        return m
    fingers = [[x+t for t in (-.43,-.15,.15,.43)] for x in (-3.6,3.6)]
    for s,edges in zip((-1,1),fingers):
        yield 'web',shape(cut_stock([-4.4,*fingers[0],*fingers[1],4.4],[-1,-.6,0],
                sorted(s*u for u in (3,4,4.4)),lambda i,j,k:
                j==0 or k==(0 if s<0 else 1) or i not in (1,3,5,7)))
        yield 'fork',shape(cut_stock([3.6*s-.55,*edges,3.6*s+.55],[-.6,0],[-4,-3,3,4],
                lambda i,j,k:k==1 or i in (1,3)))


def tower(h):
    for role,m in cage():
        yield role,m.apply_translation([0,h,0])
    for role,m in bell():
        yield role,m.apply_translation([0,h+.5,0])
    for s in (-1,1):
        for x in (-3.6,3.6):
            z = 3.7*s
            yield 'mast',block(x-.55,x+.55,0,h-1,z-.6,z+.6)
            for y in range(5,h-2,5):
                yield 'band',block(x-.62,x+.62,y,y+.22,z-.65,z+.65)
            yield 'post',block(x-.33,x+.33,h,h+2,z-.33,z+.33)
        yield 'tie',block(-5,5,h+2,h+2.5,s*3.7-.34,s*3.7+.34)
    for side in range(4):
        def screen():
            for y in range(5,h-5,5):
                yield 'tie',block(-3.6,3.6,y-.4,y,3.45,3.85)
                for s in (-1,1):
                    yield 'brace',timber((s*3.6,y-4.9,3.65),(0,y-.35,3.65),.17)
            yield 'deck',block(-5,5,h-5.7,h-5.3,3.1,5)
            yield 'band',block(-5,5,h-4,h-3.84,4.72,4.94)
            for i in range(32):
                x = -4.8+i*.3
                yield 'red',timber((x,h-5.3,4.83),(x+(-1)**i*.28,h-4,4.83),.064)
        yield from place(screen(),0,0,side)
    for s in (-1,1):
        yield "plate",block(s*4.7-.25,s*4.7+.25,h+2.5,h+3,-5.65,5.65)
        yield "plate",block(-5.65,5.65,h+2.5,h+3,s*5.45-.2,s*5.45+.2)
    yield from roof(h+3,3,5.7,3.3,0,7)
    yield from roof(h+6,h*.81,3.3,.16,0,32)
    tip = h*1.81+6
    yield 'gold',block(-.16,.16,tip,tip+3,-.16,.16)
    yield 'gold',block(-1,1,tip+1.8,tip+2.08,-.14,.14)


def nave():
    for x in range(6,26,4):
        yield 'tie',block(x-.24,x+.24,12,12.5,-6,6)
        for s in (-1,1):
            for z,h in ((5,12),(13,6)):
                yield 'post',block(x-.36,x+.36,0,h,z*s-.36,z*s+.36)
                for a in (-1,1):
                    yield 'brace',timber((x,h-2,z*s),(x+a*2,h,z*s),.16)
            yield 'rafter',timber((x,12.5,6*s),(x,21.5,0),.24)
            yield 'rafter',timber((x,10.5,5*s),(x,6,14*s),.2)
            for i in range(6):
                z = (7+i)*s
                yield 'seat',block(x-1.4,x+1.4,.51,.68,z-.22,z+.22)
                for u in (x-1,x+1):
                    yield 'leg',block(u-.1,u+.1,0,.51,z-.15,z+.15)
    for s in (-1,1):
        for z,h in ((5,12),(13,6)):
            yield 'plate',block(5,25,h,h+.4,z*s-.28,z*s+.28)
        for i in range(40):
            x = 5+i*.5
            for j in range(30):
                z = (j if s>0 else -j-1)*.5
                def height(x,z):
                    return (21.75-1.5*abs(z) if j<12 else 13.2-.5*abs(z))
                yield slope('slate' if j%5 else 'seam',x,x+.5,z,z+.5,height,.16)
        for i in range(10):
            x = 5+i*2
            for j in range(12):
                if j in range(4,10) and i%2:
                    continue
                yield 'log',block(x,x+2,j*.5,j*.5+.49,13*s-.13,13*s+.13)


def members():
    for j in range(16):
        yield 'hill',block(-40-j,40+j,-j-1.4,-j-.4,-28-j,28+j)
        for i in range(4):
            x = -40-j-i*.25
            yield 'tread',block(x-.25,x,-j-i*.25-.5,-j-i*.25,-3,3)
    for i in range(160):
        yield 'board',block(i*.5-40,i*.5-39.5,-.4,0,-26,26)
    for x,z,h in TOWERS:
        yield from place(tower(h),x,z)
    for side in (0,2):
        yield from place(nave(),0,0,side)
