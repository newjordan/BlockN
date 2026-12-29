"""Mamasa-inspired royal court. Invented keyed split-culm ridge, not a survey."""
from .kigumi import block
from .woolhall import cut_stock


def saddle():
    """Two hollowed bamboo cheeks clasp the king tenon under a cross bolt."""
    for role,x in [('west',[-.4,-.24,-.18,0]),('east',[0,.18,.24,.4])]:
        side = int(role=='east')*2
        yield role,cut_stock(x,[0,.16,.3,.42,.6],[-2,-.2,-.06,.06,.2,2],
            lambda i,j,k: (i==side and not (j==2 and k==2)) or
                          (j==0 and (i==1 or k in (0,4))))
    yield 'king',cut_stock([-.32,-.18,.18,.32],[-1,0,.3,.42,.55],
        [-.32,-.2,-.06,.06,.2,.32],lambda i,j,k: j==0 or
        (i==1 and 1<=k<=3 and not (j==2 and k==2)))
    yield 'bolt',block(-.56,.56,.3,.42,-.06,.06)


def sweep(z):
    # Straight four-metre stock between sampled parabolic nodes.
    a = (z+2)//4*4-2
    return 16+.05*(a*a+(2*a+4)*(z-a))


def house():
    for x in range(-4,5,2):
        for z in range(-8,8,4):
            yield 'runner',block(x-.14,x+.14,4.45,4.8,z+.25,z+3.75)
    for s in (-1,1):
        for z in range(-6,7,4):
            x = 3.5*s
            yield 'tread',block(x-.42,x+.42,5.48,5.62,z-1.5,z+1.5)
            for u in (z-1,z+1):
                yield 'coal',block(x-.35,x+.35,5,5.48,u-.1,u+.1)
    for j in range(44):
        yield 'board',block(-5,5,4.8,5,j*.5-11,j*.5-10.5)
    for z in range(-12,13,4):
        h = sweep(z)
        slope = z*.1
        for role,m in saddle():
            m.vertices[:,1] += h+slope*m.vertices[:,2]
            yield role,m.apply_translation([0,0,z])
        foot = 10 if abs(z)<12 else .4
        stem = block(-.32,.32,foot,h-1,z-.32,z+.32)
        x,y,u = stem.vertices.T
        y[y>foot] += slope*(u[y>foot]-z)
        yield 'stem',stem
        if abs(z)==12:
            yield 'ishi',block(-.7,.7,0,.4,z-.7,z+.7)
            for j in range(14):
                for s in (-1,1):
                    horn = block(0,.8,6+j*.65,6.22+j*.65,-.15,.15)
                    x,y,_ = horn.vertices.T
                    y[:] += .5*x
                    x[:] = s*(x+.32)
                    if s<0:
                        horn.faces = horn.faces[:,::-1]
                    yield 'ivory',horn.apply_translation([0,0,z])
            continue
        yield 'tie',block(-4.6,4.6,9.5,10,z-.25,z+.25)
        yield 'sill',block(-5,5,4.3,4.8,z-.25,z+.25)
        for x in (-4,0,4):
            yield 'ishi',block(x-.62,x+.62,0,.4,z-.62,z+.62)
            yield 'post',block(x-.34,x+.34,.4,4.3,z-.34,z+.34)
            if x:
                yield 'post',block(x-.28,x+.28,5,9.28,z-.28,z+.28)
                yield 'brass',block(x-.34,x+.34,9.28,9.5,z-.34,z+.34)
    for s in (-1,1):
        for j in range(20):
            x = j*.5-5
            for k in range(10):
                if not (j in (5,6,13,14) and k<6):
                    yield ('ochre','red','coal','red')[(j+k)%4],block(
                        x,x+.5,5+k*.5,5.5+k*.5,s*10-.12,s*10+.12)
            g = block(x,x+.5,10,21,s*10-.12,s*10+.12)
            X,y,z = g.vertices.T
            t = y>10
            y[t] = sweep(z[t])-.9*(abs(X[t])-.4)
            yield 'red' if j%2 else 'ochre',g
        for j in range(40):
            u = j*.5-10
            for k in range(10):
                if k in (4,5,6) and j%8 in (2,3,4,5):
                    continue
                yield ('red','coal','ochre','red')[(j-k)%4],block(
                    4.7*s-.1,4.7*s+.1,5+k*.5,5.5+k*.5,u,u+.5)
        for j in range(20):
            yield 'tread',block(s*2- .56,s*2+.56,j*.25+.25,j*.25+.39,-17+j*.3,-16.7+j*.3)
        for x in (2*s-.46,2*s+.46):
            string = block(x-.08,x+.08,0,.25,-17,-11)
            string.vertices[:,1] += (string.vertices[:,2]+17)*5/6
            yield 'sill',string
        for j in range(56):
            u = j*.5-14
            def roof(a,b,c,d):
                m = block(*sorted((s*a,s*b)),c,d,u,u+.5)
                x,y,z = m.vertices.T
                y[:] += sweep(z)-.9*(abs(x)-.4)
                return m
            yield 'rib',roof(.4,6.4,0,.24)
            for k in range(18):
                r = 'brass' if j in (1,54) or k==17 else ('reed','leaf','fern')[(j*7+k*k)%3]
                yield r,roof(.4+k/3,.4+(k+1)/3,.24,.35+.04*(j%2))
    for j in range(56):
        m = block(-.44,.44,.6,.78,j*.5-14,j*.5-13.5)
        m.vertices[:,1] += sweep(m.vertices[:,2])
        yield 'coal',m


def members():
    yield 'ground',block(-33,33,-.8,0,-55,55)
    stock = list(house())
    for i in (-1,0,1):
        for j in (-1,0,1):
            scale = 1.32 if i==j==0 else .88 if i else 1
            for role,m in stock:
                yield role,m.copy().apply_scale(scale).apply_translation([21*i,0,36*j])
