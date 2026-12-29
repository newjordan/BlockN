"""Røros winter copper bourse · imagined descending market bridges, metres Y up."""
from .kigumi import block
from .garan import slope
from .bonsho import rod
from .woolhall import cut_stock


def splice():
    """Slide together across Z, then drive two square dogs astride the tail roots."""
    xs = [-4,-.68,-.6,-.52,.6,4]
    ys = [0,.16,.24,.32,.56,.96,1.04,1.12,1.36,1.6]
    for side,name in enumerate(('tail','socket')):
        def retain(i,j,k):
            if i in (1,2) and j in (1,2,5,6):
                return False
            male = i<2 or (i<4 and j in (2,3,6,7))
            return male != side
        m = cut_stock(xs,ys,[-.4,.4],retain)
        x,y,_ = m.vertices.T
        for c in (.4,1.2):
            y[(x==.6)&(abs(y-c+.24)<1e-8)] = c-.32
            mask = (x==.6)&(abs(y-c)<.2)
            y[mask] = c+1.65*(y[mask]-c)
        yield name,m
    for c in (.4,1.2):
        yield 'dog',block(-.68,-.52,c-.24,c-.08,-.59,.59)


def bent(h):
    # Three housed horizontal rails pass halfway through each trestle leg.
    levels = [h*f for f in (.24,.51,.78)]
    ys = [.6,*[v for a in levels for v in (a,a+.32)],h-.6]
    for z in (-6,6):
        yield 'ishi',block(-1,1,0,.6,z-1,z+1)
        yield 'leg',cut_stock([-.42,0,.42],ys,[z-.42,z+.42],lambda i,j,k:i==0 or j%2==0)
    for a in levels:
        yield 'rail',cut_stock([-.24,0,.42],[a,a+.32],[-7,-6.42,-5.58,5.58,6.42,7],
                               lambda i,j,k:i or k%2==0)
    m = block(-.6,.6,h-.6,h,-7,7)
    top = m.vertices[:,1]==h
    m.vertices[top,1] -= m.vertices[top,0]/8
    yield "sill",m


def hall(cx,rise):
    # Transverse gable over two bays, resting on continuous side plates.
    def roof(x,z):
        return 7+rise*(1-abs(x-cx)/8)
    for j in range(-7,8,2):
        yield 'tie',block(cx-8,cx+8,6.5,7,j-.19,j+.19)
        yield 'king',block(cx-.16,cx+.16,7,7+rise,j-.14,j+.14)
        for s in (-1,1):
            a,b = sorted((cx,cx+s*8))
            yield slope('rafter',a,b,j-.16,j+.16,roof,.36)
            yield 'strut',rod((cx,7,j),(cx+s*4,7+rise/2,j),.13)
    for i in range(-32,32):
        x = cx+i/4
        for j in range(-18,18):
            name = ('snow','frost','snow','ice')[(i+j//3)%4] if abs(i+.5)>3 else 'verdigris'
            yield slope(name,x,x+.25,j*.45,(j+1)*.45,lambda u,v:roof(u,v)+.36,.13)
        for z in (-7.46,7.32):
            m = block(x,x+.25,6,7,z,z+.14)
            top = m.vertices[:,1]>6
            m.vertices[top,1] = roof(m.vertices[top,0],z)+.36
            yield ('red' if i%5 else 'ochre'),m
    for s in (-1,1):
        z = 7.55*s
        for i in range(-16,17):
            x = cx+i*.45
            yield 'cream',block(x-.06,x+.06,6.3,roof(x,z),z-.09,z+.09)
        for d in (-1,1):
            yield 'barge',rod((cx+d*8,7,z),(cx-d*.75,7+rise*1.09375,z),.19)
    yield 'copper',block(cx-.22,cx+.22,7.49+rise,7.8+rise,-8.1,8.1)


def market():
    for x in range(-48,48,8):
        for z in (-6,6):
            for role,m in splice():
                yield role,m.apply_translation((x+4,0,z))
        for i in range(32):
            a = x+i/4
            yield 'board',block(a,a+.25,1.6,1.88,-7,7)
        for s in (-1,1):
            z = s*6
            for i in range(2):
                a = x+2+4*i
                yield 'post',block(a-.28,a+.28,1.88,6,z-.28,z+.28)
                for d in (-1,1):
                    yield 'knee',rod((a,4.35,z),(a+d*1.6,6,z),.12)
            for i in range(20):
                a = x+i*.4
                yield 'red',block(a,a+.38,1.88,3.1,z-.08,z+.08)
            yield 'counter',block(x+.5,x+7.5,1.88,2.8,s*4-.85,s*4+.85)
            for i in range(12):
                for j in range(1+i%4):
                    a = x+1+i*.54
                    yield 'copper',block(a,a+.45,2.8+j*.2,3+j*.2,s*4-.62,s*4+.62)
    for z in (-6,6):
        yield 'plate',block(-48,48,6,6.5,z-.32,z+.32)
    for i,r in enumerate((7,10,16,12,9,6)):
        yield from hall(16*i-40,r)


def members():
    yield 'frost',block(-51,51,-.6,0,-30,30)
    for z in (-20,0,20):
        base = 14+(6 if not z else 0)
        for x in range(-48,49,8):
            h = base-x/8
            for role,m in bent(h):
                yield role,m.apply_translation((x,0,z))
            if x<48:
                for s in (-1,1):
                    yield 'rake',rod((x,h*.24,z+6*s),(x+8,(h-1)*.78,z+6*s),.2)
        for role,m in market():
            m.vertices[:,1] -= m.vertices[:,0]/8
            yield role,m.apply_translation((0,base,z))
