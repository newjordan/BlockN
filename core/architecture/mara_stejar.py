"""Stejar: imagined Maramureș hill church. Alternating stopped oak tails, Y up, m."""
from .woolhall import cut_stock
from .kigumi import block
from .garan import place, slope
from .hida import timber
from .mara_choir import roof, bell


def course():
    # Two uninterrupted bottom lips. Both ends of each return drop in together.
    def flare(m):
        for p in m.vertices:
            if abs(p[2])==5 and abs(abs(p[0])-4.6)<.21:
                p[0] += .6*(p[0]-(4.6 if p[0]>0 else -4.6))
        return m
    for s in (-1,1):
        yield 'liprail',flare(cut_stock([-5.25,-4.8,-4.4,4.4,4.8,5.25],[0,.2,.65],
            sorted([s*4.2,s*5]),lambda i,j,k: j==0 or i not in (1,3)))
        yield 'tail',flare(cut_stock(sorted(s*u for u in (4.2,4.4,4.8,5)),[0,.2,.65],
            [-5,-4.2,4.2,5],lambda i,j,k: k==1 or (i==1 and j==1)))


def tower(levels):
    h = levels*.65
    yield 'ishi',block(-6,6,-1,0,-6,6)
    for j in range(levels):
        for r,m in place(course(),0,0,j%2):
            yield r,m.apply_translation([0,j*.65,0])
    yield 'board',block(-6,6,h,h+.4,-6,6)
    for side in range(4):
        def arcade():
            for i in range(6):
                x = -4.6+i*9.2/6
                yield 'post',block(x-.21,x+.21,h+.4,h+6,4.39,4.81)
                for s in (-1,1):
                    yield 'brace',timber((x,h+4.6,4.6),(x+s*.76,h+6,4.6),.11)
            yield 'tie',block(-4.85,4.35,h+6,h+6.5,4.35,4.85)
            yield 'board',block(-6,6,h+1.7,h+1.86,5.75,6)
            for i in range(40):
                x = -6+i*.3
                yield 'red',block(x,x+.12,h+.4,h+1.7,5.8,5.95)
        yield from place(arcade(),0,0,side)
    for role,m in bell():
        yield role,m.apply_translation([0,h+5,0])
    for s in (-1,1):
        yield 'post',block(s*3.8-.2,s*3.8+.2,h+.4,h+4.5,-.25,.25)
    yield from roof(h+6.5,3,6.6,3.5,0,9)
    yield from roof(h+9.5,24,3.5,.22,0,48)
    yield 'gold',block(-.21,.21,h+33.5,h+37,-.21,.21)
    yield 'gold',block(-1,1,h+35.4,h+35.7,-.17,.17)


def nave():
    yield 'ishi',block(-11,11,-1,0,-14,24)
    for i in range(80):
        x = -10+i*.25
        yield 'board',block(x,x+.248,0,.18,-14,24)
    for s in (-1,1):
        for j in range(20):
            y = .18+j*.39
            yield 'oak',block(s*10-.21,s*10+.21,y,y+.38,-14,24)
            z = 5+19*s
            for a,b in ([(-10,10)] if s>0 or j>=10 else [(-10,-2),(2,10)]):
                yield 'oak',block(a,b,y,y+.38,z-.2,z+.2)
        for i in range(-24,24):
            x = i/4
            yield 'board',block(x,x+.245,8,22-1.5*max(abs(x),abs(x+.25)),z-.15,z+.15)
        for side in (-1,1):
            for i in range(16):
                a,b = sorted((side*(6+i/4),side*(6+(i+1)/4)))
                yield "board",block(a,b,7.98,13-.89*(i+1)/4,z-.14,z+.14)
        for start,n,h,p in [(6,20,13,.89),(0,28,22,1.5)]:
            for i in range(n):
                a,b = sorted([s*(start+i/4),s*(start+(i+1)/4)])
                for j in range(100):
                    z = -15+.4*j
                    yield slope('kawara' if (i+j)%11 else 'slate',a,b,z,z+.4,
                                lambda x,z:h-p*(abs(x)-start),.16+.04*(i%2))
        for j in range(90):
            z = -14+j*.42
            yield 'red',block(6*s-.09,6*s+.09,8,13,z,z+.13)
        for j in range(16):
            z = -11+1.65*j
            a,b = sorted([1.4*s,5.5*s])
            yield 'bench',block(a,b,.18,.68,z,z+.54)
            yield 'board',block(a,b,.68,1.18,z,z+.11)
    for z in range(-13,24,3):
        yield 'tie',block(-6.4,6.4,12.5,13,z-.21,z+.21)
        for s in (-1,1):
            x = 6*s
            yield 'post',block(x-.23,x+.23,.18,12.5,z-.23,z+.23)
            yield 'brace',timber((x,9,z),(s*3,12.5,z),.17)
            yield 'rib',timber((x,12.8,z),(0,21.8,z),.16)
            yield 'rib',timber((x,12.8,z),(10*s,8,z),.16)
    yield 'deck',block(-6,6,.18,.92,17,23)
    for i in range(-5,6):
        for j in range(6):
            y = .92+j*1.5
            yield 'gold',block(i-.5,i+.5,y,y+1.5,21,21.3)
            yield ('blue' if (i+j)%2 else 'red'),block(i-.43,i+.43,y+.09,y+1.41,20.92,21)
            yield 'gold',block(i-.08,i+.08,y+.35,y+1.15,20.8,20.92)
            yield 'gold',block(i-.29,i+.29,y+.8,y+.94,20.72,20.8)


def members():
    yield 'earth',block(-34,34,-7,-6,-38,40)
    for j in range(5):
        yield 'clay',block(-20+j,20-j,-6+j,-5+j,-23+j,40-j)
    yield from nave()
    yield "ishi",block(-4,4,-1,0,-19,-14)
    yield "tread",block(-2,2,0,.18,-14.5,-14)
    for x,z,n,scale,y in [(0,30,40,1,0),(-24,-22,22,.72,-5),(24,-22,22,.72,-5)]:
        for r,m in place(tower(n),x,z,scale=scale):
            yield r,m.apply_translation([0,y if scale==1 else y-.28,0])
    for i in range(30):
        yield 'tread',block(-4,4,-6,-.2*i,-19-.46*(i+1),-19-.46*i)
