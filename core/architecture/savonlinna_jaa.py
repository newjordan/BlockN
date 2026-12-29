"""Savonlinna Jää — imagined Saimaa ice regatta grandstand. Metres, Y up."""
from .kigumi import block
from .woolhall import cut_stock, brace
from .garan import slope


def partner(peak):
    """Two bearing shoulders and two opposite drives under the birch crosshead."""
    a = [-.8,-.6,-.4,.4,.6,.8]
    yield 'birch',cut_stock([-8,*a[1:-1],24],[6,6.6,7.2],a,
        lambda i,j,k: max(abs(i-2),abs(k-2))>j)
    slots = [-.4,-.33,-.09,.09,.33,.4]
    def taper(m):
        for p in m.vertices:
            if p[1]==5.65 and .08<abs(p[2])<.34:
                p[1] += (.15 if p[2]>0 else -.15)*p[0]
        return m
    def solid(i,j,k):
        r = max(abs(i-2),abs(k-4)-2)
        return (r<=max(0,j-2) and not (j==1 and k in (3,5)))
    yield 'mast',taper(cut_stock(a,[5.25,5.65,6,6.6,7.2,peak],
                                [*a[:2],*slots,*a[-2:]],solid))
    for s in (-1,1):
        yield 'key',taper(cut_stock([-1.3,-.4,.4,1.3],[5.65,6],
                                    sorted((s*.09,s*.33)),lambda *p:True))


def sail(peak):
    yield from partner(peak)
    for x in (-7.5,-2,2,23.5):
        yield 'ishi',block(x-.7,x+.7,-.75,0,-.75,.75)
        yield 'post',block(x-.42,x+.42,0,6,-.42,.42)
        for s in (-1,1):
            if -8<x+2*s<24 and abs(x+2*s)>1:
                yield 'knee',brace(x,3.4,0,2*s,2.6)
    for x in (-7.5,23.5):
        yield 'stool',block(x-.3,x+.3,7.2,8,-.3,.3)
    for s,run in ((-1,8),(1,24)):
        def height(x,z):
            return 9+(peak-9)*(1-s*x/run)*(1-abs(z)/8)
        for i in range(run*2):
            lo,hi = sorted((s*i/2,s*(i+1)/2))
            for j in range(-32,32):
                role = 'blue' if i in (4,5,run*2-2) or j in (-28,27) else 'linen'
                yield slope(role,lo,hi,j/4,(j+1)/4,height,.12)
        # Two straight halves of each fore-and-aft roof rib.
        for i in range(1,run+1):
            x = s*(i-.12)
            for z in (-8,0):
                yield slope('rib',x-.12,x+.12,z,z+8,lambda a,b:height(a,b)-.32,.32)
            if i%4==0:
                h = height(x,0)-1.12
                yield 'hanger',block(x-.12,x+.12,7.2,h,-.14,.14)
                yield 'web',brace(x-3*s,7.2,0,3*s,h-7.2)
        yield slope('spar',*sorted((s*.8,s*run)),-.32,.32,
                    lambda a,b:height(a,0)-1.12,.8)
    for s in (-1,1):
        yield slope('stay',-.32,.32,*sorted((s*.8,s*8)),
                            lambda a,b:9+(peak-9)*(1-s*b/8)-.6,.6)
    # Terraced spectator decks leaving a broad central ice lane.
    for side in (-1,1):
        x = -3 if side<0 else 18
        for row in range(10):
            a,b = sorted((x+side*row*.4,x+side*(row+1)*.4))
            h = .32*(row+1)
            for z in (-7.8,.2):
                yield 'riser',block(a,b,0,h,z,z+7.6)
                for i in range(12):
                    u = z+.64*i
                    yield 'seat',block(a,b,h,h+.09,u,u+.55)
    for i in range(64):
        z = i/4-8
        for a,b in ((-8,3),(17,24)):
            yield 'board',block(a,b,-.25,0,z,z+.25)
    yield 'ice',block(3,17,-.3,0,-8,8)


PEAKS = (20,28,36,36,28,20)


def members():
    for i,peak in enumerate(PEAKS):
        for role,m in sail(peak):
            yield role,m.apply_translation((-8,0,16*i-40))
    for x in (-15.5,-8,15.5):
        for z in range(-48,49,16):
            yield 'ishi',block(x-.65,x+.65,-.75,0,z-.65,z+.65)
            yield 'post',block(x-.32,x+.32,0,8,z-.32,z+.32)
            for s in (-1,1):
                if abs(z+s)<48:
                    yield 'knee',brace(0,5,0,s*3,3).apply_transform(
                        [[0,0,-1,x],[0,1,0,0],[1,0,0,z],[0,0,0,1]])
        if x!=-8:
            for z in range(-48,48,16):
                yield 'rail',block(x-.27,x+.27,8,8.68,z+.25,z+15.75)
    for z in range(-48,49,16):
        yield 'valley',block(-16,16,8,8.68,z-.25,z+.25)
