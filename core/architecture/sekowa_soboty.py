"""Sękowa-inspired processional church. Speculative fir construction, metres Y up."""
from .garan import place
from .hida import timber
from .kigumi import block
from .mara_turn import pinnacle
from .mara_choir import bell, roof
from .woolhall import cut_stock


def forks(d=.04):
    """Split king foot: opposed tapered oak pins through two independent tongues."""
    x = [-.65,-.54,-.43,-.27,-.16,.16,.27,.43,.54,.65]
    y = [11,11.36,11.54,11.9]
    z = [-.48,-.25,.25,.48]

    def drive(m):
        for p in m.vertices:
            if abs(p[1]-11.45)<.1:
                p[1] += (1 if p[0]>0 else -1)*(p[1]-11.45)*d*p[2]/.09
        return m
    yield 'tie',drive(cut_stock([-10,*x[1:-1],10],y,z,lambda i,j,k:
                       not (k==1 and i not in (0,4,8) or j==1 and i in (2,6))))
    yield 'king',drive(cut_stock(x,[10.78,*y,24],[-.36,-.25,.25,.36],lambda i,j,k:
                        j==4 or k==1 and i not in (0,4,8) and not(j==2 and i in (2,6))))
    for a in (-.35,.35):
        yield 'pin',drive(block(a-.08,a+.08,11.36,11.54,-.77,.77))


def bent():
    yield from forks()
    for s in (-1,1):
        yield 'fir',block(s*9-.44,s*9+.44,0,11,-.45,.45)
        yield 'principal',timber((s*9,11.9,0),(0,24,0),.3)
        yield 'strut',timber((s*.52,13,0),(s*4.7,17.6,0),.21)
        yield 'knee',timber((s*9,7,0),(s*5,11,0),.23)
        yield 'arcade',block(s*14-.27,s*14+.27,0,4.8,-.27,.27)
        yield 'lean',timber((s*9,8,0),(s*15,4.4,0),.19)
        for t in (-1,1):
            yield 'brace',timber((s*14,3,0),(s*14,4.6,t*1.35),.13)


def shingles(start,end,n,z0,count):
    """Continuous folded roof beds, with staggered half courses at verge."""
    for j in range(n):
        for i in range(count+j%2):
            a = max(0,i-.5*(j%2))
            b = min(count,i+1-.5*(j%2))
            m = block(j/n,(j+1)/n,0,.16,z0+a*.5,z0+b*.5)
            t = m.vertices[:,0].copy()
            m.vertices[:,0] = 0
            for k in range(2):
                m.vertices[:,k] += start[k]+(end[k]-start[k])*t
            yield 'copper' if not j or not a or b==count else 'kawara',m


def tower():
    for s in (-1,1):
        for t in (-1,1):
            yield 'mast',timber((s*7,0,t*7),(s*4,26,t*4),.38)
    for side in range(4):
        yield from place(belface(),0,0,side)
    for x in (-3.6,3.6):
        yield 'pier',block(x-.35,x+.35,0,23.5,-.4,.4)
    for r,m in bell():
        yield r,m.apply_translation([0,24,0])
    yield from roof(17,2,8,5,0,7)
    yield from roof(26,5,8,3,0,13)
    yield from pinnacle(31,19,3,39)


def belface():
    for j in range(34):
        for i in range(40):
            if j<10 and 15<=i<25:
                continue
            m = block(i/20-1,(i+1)/20-1,j*.5,j*.5+.5,.45,.6)
            x,y,z = m.vertices.T
            x *= 7.6-y*3/26
            z += 7-y*3/26
            yield 'clad' if j%6 else 'oak',m
    for h in (19,25.5):
        yield 'beam',block(-5,5,h,h+.5,4,5)
    for i in range(-6,7):
        yield 'slat',block(i*.6-.13,i*.6+.13,19.5,25.5,4.3,4.6)


def members():
    yield 'earth',block(-27,27,-1,-.4,-57,42)
    yield 'ishi',block(-16,16,-.4,0,-46,31)
    yield from place(tower(),0,-38)
    for z in range(-30,31,3):
        yield from place(bent(),0,z)
    for s in (-1,1):
        yield 'rail',block(s*14-.23,s*14+.23,4.45,4.8,-30.4,30.4)
        for x,y,u,v,n in [(10,11.05,0,24.45,34),(15.5,4.32,9.24,8.08,15)]:
            yield from skin(s,x,y,u,v,n)
        for i in range(20):
            z = -30+i*3
            for j in range(28):
                if 21<=j<26 and i%2:
                    continue
                yield 'log',block(s*9-.24,s*9+.24,j*11/28,(j+1)*11/28,z+.45,z+2.55)
            if i%2:
                yield 'amber',block(s*9-.05,s*9+.05,8.25,26*11/28,z+.45,z+2.55)
                for a in (1,1.5,2):
                    yield 'oak',block(s*9-.15,s*9+.15,8.25,26*11/28,z+a-.05,z+a+.05)
        for j in range(60):
            w = min(9,(24-j*.4)*.74)
            l = 2 if j<13 and s<0 else 0
            for t in (-1,1):
                yield 'clad',block(*sorted((t*l,t*w)),j*.4,j*.4+.4,s*30.55-.1,s*30.55+.1)
    yield 'ridge',block(-.24,.24,24,24.8,-31,31)
    for i in range(44):
        yield 'bench',block(-8,-2,.55,.8,i-21,i-20.5)
        yield 'bench',block(2,8,.55,.8,i-21,i-20.5)
        for x in (-7,-3,3,7):
            yield 'foot',block(x-.14,x+.14,0,.55,i-21,i-20.5)
    yield 'dais',block(-6,6,0,.65,24,29)
    yield 'gold',block(-.2,.2,.65,9,27,27.4)
    yield 'gold',block(-2,2,6,6.4,27,27.4)


def skin(s,x,y,u,v,n):
    for r,m in shingles((u,v),(x,y),n,-31,124):
        if s<0:
            m.apply_scale([-1,1,1])
        yield r,m
