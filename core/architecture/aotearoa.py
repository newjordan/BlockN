"""Three waka galleries. Māori-inspired fantasy, abstract openwork rather than
ancestral figures. Flax bands model tied envelopes, not individual fibres. Y up.
"""
from .garan import place, slope
from .kigumi import block
from .woolhall import crown, cut_stock, brace


def scarf():
    """Jogged lap; two recessed bands capture both sides of the stop."""
    xs = [-.6,-.5,.5,.6]
    ys = [0,.1,.48,.72,1.1,1.2]
    zs = [-2,-1,-.8,-.64,-.24,.24,.64,.8,1,2]
    def wood(i,j,k):
        return k not in (2,6) or (i==1 and 0<j<4)
    def nose(i,j,k):
        return k==0 or (k<8 and j>=(2 if k==4 else 3))
    yield 'nose',cut_stock(xs,ys,zs,lambda *p: wood(*p) and nose(*p))
    yield 'heel',cut_stock(xs,ys,zs,lambda *p: wood(*p) and not nose(*p))
    for z in (-.8,.64):
        yield 'flax',cut_stock(xs,[0,.1,1.1,1.2],[z,z+.16],lambda i,j,k: i!=1 or j!=1)


def waka():
    for role,m in scarf():
        yield role,m.apply_translation([0,2,-37])
    for i in range(40):
        def shape(m):
            x,y,z = m.vertices.T
            t = ((z+15)/20)**4
            x *= 1-.66*t
            y += t
            return m
        yield 'sole',shape(block(-1.8,1.8,1,1.24,i-35,i-34))
        for s in (-1,1):
            for j in range(8):
                a,b = sorted((s*1.62,s*1.8))
                plank = block(a,b,1.24+.24*j,1.48+.24*j,i-35,i-34)
                plank.vertices[:,0] += s*.25*(plank.vertices[:,1]-1.24)
                yield 'stripe' if j in (5,7) else 'strake',shape(plank)
        if i%2:
            yield 'seat',shape(block(-1.92,1.92,2.44,2.6,i-35,i-34.6))
        if i%5==0 and i:
            foot = block(-2,2,0,1,i-35,i-34)
            x,y,z = foot.vertices.T
            y *= 1+((z+15)/20)**4
            yield 'foot',foot
    for z,h in [(-39.4,9),(5,13)]:
        yield 'stem',block(-.6,.6,2,h,z,z+.4)
        for j in range(3,h):
            for s in (-1,1):
                yield 'curl',brace(0,j,z-.12,s*.57,.8)
    for z in (-35,4.8):
        yield 'end',block(-.56,.56,2.24,4.1,z,z+.2)


def gallery():
    def roof(x,z=None):
        return 23.4-.49*abs(x)
    for z in range(-15,46,5):
        yield from place(crown(),0,z,scale=1.5)
        for s in (-1,1):
            x = s*14.5
            yield 'pillar',block(x-.49,x+.49,0,15,z-.52,z+.52)
            yield 'knee',brace(x,10,z,-4*s,5)
            shoe = block(x-.48,x+.48,16.05,17,z-.37,z+.37)
            v = shoe.vertices
            v[v[:,1]>16.5,1] = roof(v[v[:,1]>16.5,0])
            yield "shoe",shoe

            a,b = sorted((0,s*18))
            yield slope('principal',a,b,z-.37,z+.37,roof,.6)
            yield 'strut',brace(5*s,16.05,z,3*s,roof(8)-16.05)
    yield 'ridge',block(-.46,.46,24.48,25.3,-17,47)
    for s in (-1,1):
        for j in range(18):
            a,b = sorted((s*j,s*(j+1)))
            yield slope('purlin',a,a+.28,-17,47,lambda x,z: roof(x)+.6,.25)
            for k in range(128):
                z = k*.5-17
                yield slope('reed' if (j+k)%4 else 'straw',a,b,z,z+.499,lambda x,z: roof(x)+.85,.23)
        for i in range(120):
            z = -15+i*.5
            x = 15.2*s
            yield 'slat',block(x-.12,x+.12,0,roof(x),z,z+.26)
            for j in range(6):
                yield 'weave' if (i+j)%4 else 'shell',block(x-.16,x+.16,1+j*2,1.22+j*2,z,z+.5)
        # Pierced rake, continuous upper and lower rails and alternating inlays.
        for z in (-17.7,47):
            for j in range(20):
                a,b = sorted((j*s,(j+1)*s))
                m = cut_stock([a,a+.22,b-.22,b],[0,.46,1.84,2.3],[z,z+.7],
                              lambda i,k,l: i!=1 or k!=1)
                m.vertices[:,1] += 22.2-.49*abs(m.vertices[:,0])
                yield 'barge',m
                for y in (22.43,24.27):
                    yield slope('shell' if j%2 else 'ink',a+.08,b-.08,z-.12,z,
                                lambda x,z: y-.13-.49*abs(x),.26)
    for x in range(-14,15):
        yield 'back',block(x-.49,x+.49,0,roof(x)-.25,45.6,46)
    for x in (-9,0,9):
        yield from place(waka(),x,0)


def members():
    yield 'earth',block(-68,68,-.6,0,-50,50)
    for s in (-1,0,1):
        yield from place(gallery(),44*s,0,scale=1 if not s else .81)
    for s in (-1,1):
        for i in range(23):
            x,z = s*23,4*i-44
            yield 'pale',block(x-.4,x+.4,0,5+i%3,z-.4,z+.4)
            for y in (1,3):
                yield 'rail',block(x-.25,x+.25,y,y+.35,z+.4,z+3.6)
