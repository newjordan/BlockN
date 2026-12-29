"""Roskilde shipwrights' church study. Five clinker vaults; metres, Y up."""
from .garan import place, slope
from .kigumi import block
from .woolhall import brace, cut_stock


def saddle():
    """Rebate each half keel from inside, drive one oak key through both cheeks."""
    y = [0,.19,.43,.65,1]
    z = [-2,-.34,-.13,.13,.34,2]
    def draw(m):
        for v in m.vertices:
            if abs(v[1]-.43)<1e-8:
                v[1] += .08*v[0]
        return m
    for s in (-1,1):
        xs = sorted([s*.3,s*.6,s])
        yield 'keel',draw(cut_stock(xs,y,z,lambda i,j,k: not (
            (i==(s<0) and j<3 and 1<=k<=3) or j==1 and k==2)))
    yield 'saddle',draw(cut_stock([-1,-.6,.6,1],[-.65,*y[:-1]],z[1:-1],
        lambda i,j,k: j==0 or i==1 and not (j==2 and k==1)))
    yield 'key',draw(block(-1.32,1.32,.19,.43,-.13,.13))


def fall(x):
    # Faceted mould: common ordinates for the ribs and overlapping planks.
    t = (abs(x)-1)*4
    i = t//1
    return -(i*i+(2*i+1)*(t-i))/160


def bent(h):
    for r,m in saddle():
        yield r,m.apply_translation([0,h,0])
    foot = h-10.65
    yield 'tie',block(-11.5,11.5,foot-.6,foot,-.33,.33)
    yield 'king',block(-.31,.31,foot,h-.65,-.32,.32)
    for s in (-1,1):
        x = 10.55*s
        yield 'pad',block(x-.8,x+.8,-.65,0,-.8,.8)
        yield 'mast',block(x-.44,x+.44,0,foot-.6,-.44,.44)
        yield 'knee',brace(x,foot-5.6,0,-4*s,5)
        for i in range(40):
            a,b = sorted([s*(1+i/4),s*(1.25+i/4)])
            yield slope('rib',a,b,-.34,.34,lambda u,v:h+fall(u)-.65,.65)
        for d in (3,6,9):
            yield 'web',block(d*s-.14,d*s+.14,foot,h+fall(d)-.65,-.16,.16)


def nave(n,h):
    for j in range(-n,n+1):
        yield from place(bent(h),0,j*4)
    end = n*4+2
    yield 'cap',block(-1.12,1.12,h+1,h+1.24,-end,end)
    for s in (-1,1):
        for j in range(-end,end):
            for i in range(40):
                start = 1+i/4
                a,b = sorted([s*start,s*(start+.29)])
                yield slope(('tar','sea','tar','ochre')[i%4],a,b,j+(.13 if i<2 and j%4==0 else 0),
                    j+1-(.13 if i<2 and j%4==3 else 0),
                    lambda u,v:h+fall(u)+.72*(abs(u)-start),.18)
        for j in range(-n,n):
            z = 4*j
            x = s*10.55
            yield 'plate',block(x-.32,x+.32,h-12,h-11.4,z+.44,z+3.56)
            for i in range(18):
                u = s*(1.6+i*.45)
                yield 'board',block(u-.225,u+.225,-.24,0,z,z+4)
            for d in (1,3):
                yield 'leg',block(s*5-.2,s*5+.2,0,.5,z+d-.12,z+d+.12)
                yield 'pew',block(5*s-3,5*s+3,.5,.62,z+d-.21,z+d+.21)
        for x in (-10.55,10.55):
            z = s*(end-1.75)
            yield 'return',block(x-.3,x+.3,h-12,h-11.6,z-.25,z+.25)
        # Serrated sunburst screen above each open portal.
        for i in range(-39,40):
            x = i*.25
            top = h+fall(max(1,abs(x)))-.7
            yield 'screen',block(x-.09,x+.09,h-11,top,s*(end-.3)-.08,s*(end-.3)+.08)
        yield 'lintel',block(-11,11,h-11.6,h-11,s*(end-.3)-.25,s*(end-.3)+.25)
        for x in (-10,10):
            yield 'jamb',block(x-.3,x+.3,0,h-11.6,s*(end-.3)-.3,s*(end-.3)+.3)
        for i in range(11):
            z = s*(end-.6+i*.12)
            yield 'prow',block(-.32,.32,h+1.24+i*.55,h+1.79+i*.55,z-.42,z+.42)
    for j in range(-end,end):
        yield 'deck',block(-11.5,11.5,-.42,-.24,j,j+1)
        yield 'aisle',block(-1.375,1.375,-.24,0,j,j+1)


def members():
    for i in range(-2,3):
        yield from place(nave(13-2*abs(i),34-7*abs(i)),23*i,0)
