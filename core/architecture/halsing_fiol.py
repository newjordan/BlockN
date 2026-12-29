"""Hälsingland Fiol — speculative midsummer dance loft, metres Y up."""
from math import sin, cos, pi
from .woolhall import block, cut_stock


def bent(slope=.08):
    """Two hanging tenons; sloping tusk beds draw shoulders onto the tie."""
    if not .04 <= slope <= .14:
        raise ValueError('tusk gradient')
    yield 'tie',cut_stock([-16,-6.32,-5.68,5.68,6.32,16],[14,15],[-.5,-.24,.24,.5],
                          lambda i,j,k: k!=1 or i not in (1,3))
    yield 'strut',block(-5.5,5.5,20.6,21.1,-.35,.35)
    for x in (-6,6):
        post = cut_stock([-.5,-.32,-.14,.14,.32,.5],[13,13.58,14,15,21.4],[-.46,-.24,.24,.46],
                         lambda i,j,k: j==3 or (k==1 and 1<=i<=3 and not(i==2 and j==1)))
        key = block(-.14,.14,13.58,14,-.96,.96)
        for role,m in [('queen',post),('tusk',key)]:
            u,y,z = m.vertices.T
            y[y==13.58] += z[y==13.58]*slope
            y[y>21] -= u[y>21]*.6*(x/6)
            yield role,m.apply_translation([x,0,0])


def fiddle():
    # Paired bouts, narrow C waist and a four-string fingerboard.
    outline = [(.0,.32),(.5,1.8),(1.4,2.5),(2.4,2.65),(3.4,2.3),(3.6,1.7),
               (4.3,1.38),(5,1.62),(5.25,2.12),(6.3,2),(7.1,1.44),(7.6,.44)]
    for (a,w),(b,W) in zip(outline,outline[1:]):
        for i in range(-16,16):
            m = block(i/16,(i+1)/16,a,b,-.44,.44)
            x,y,z = m.vertices.T
            x *= w+(W-w)*(y-a)/(b-a)
            yield ('rim' if i in (-16,15) else 'light'),m.apply_translation([0,2,0])
    yield 'rim',block(-.4,.4,9.6,13,-.44,.36)
    yield 'ebony',block(-.42,.42,7,12.6,-.56,-.44)
    yield 'rim',block(-.6,.6,12.6,13.36,-.65,-.44)
    yield 'bridge',block(-.85,.85,5.4,5.62,-.65,-.44)
    yield 'ebony',block(-.46,.46,2.6,3.7,-.65,-.44)
    for i in range(4):
        x = (i-1.5)*.2
        yield 'string',block(x-.03,x+.03,3,12.7,-.71,-.65)
    for s in (-1,1):
        for j in range(20):
            x = s*(1+.17*sin(j*pi/10))
            yield 'ebony',block(x-.08,x+.08,4.7+j*.1,4.8+j*.1,-.52,-.44)
        x = s*.27
        yield 'string',block(x-.04,x+.04,13,14,-.05,.05)


def members():
    yield 'ishi',block(-23,23,-1,-.2,-34,34)
    for i in range(-88,88):
        for j in range(-5,5):
            yield ('board' if i%3 else 'pine'),block(i/4,(i+1)/4,-.2,0,j*6.4,(j+1)*6.4)
    yield from fiddle()
    for z in range(-30,31,3):
        for role,m in bent():
            yield role,m.apply_translation([0,0,z])
        for s in (-1,1):
            x = s*15
            yield 'ishi',block(x-.8,x+.8,0,.6,z-.8,z+.8)
            yield 'pine',block(x-.5,x+.5,.6,14,z-.5,z+.5)
            heel = block(x-.48,x+.48,15,16,z-.42,z+.42)
            u,y,_ = heel.vertices.T
            y[y>15] -= .6*s*(u[y>15]-x)
            yield 'pine',heel
            r = block(min(0,17*s),max(0,17*s),25,25.6,z-.38,z+.38)
            r.vertices[:,1] -= .6*abs(r.vertices[:,0])
            yield 'rafter',r
            for j in range(12):
                yield ('blue' if j%2 else 'string'),block(x-.54,x+.54,11+j*.23,11.12+j*.23,z-.54,z+.54)
    for s in (-1,1):
        for i in range(34):
            a,b = sorted((s*i/2,s*(i+1)/2))
            for j in range(-64,64):
                m = block(a,b,25.6,25.85,j/2,(j+1)/2)
                m.vertices[:,1] -= .6*abs(m.vertices[:,0])
                yield ('slate' if (i*13+j*17)%7 else 'ash'),m
        for i in range(-60,60):
            x = i/4
            top = 25-.6*abs(x+.125)
            z = 30.6*s
            yield 'red',block(x,x+.25,9 if abs(x+.125)<4 else 0,top,z-.1,z+.1)
            for j in range(3):
                h = 11+j*1.45
                w = .54-abs((i%12)-5.5)*.09
                yield ('string' if j==1 else 'apron'),block(x,x+.25,h-w,h+w,z+s*.16-.06,z+s*.16+.06)
        for i in range(48):
            angle = i*pi/24
            x,y = 3.4*cos(angle),19+3.4*sin(angle)
            yield 'apron',block(x-.22,x+.22,y-.22,y+.22,s*30.84-.14,s*30.84+.14)
            m = block(-.07,.07,.1,3.26,-.08,.08)
            u,v,_ = m.vertices.copy().T
            m.vertices[:,0] = v*cos(angle)+u*sin(angle)
            m.vertices[:,1] = v*sin(angle)-u*cos(angle)
            yield ('blue' if i%2 else 'string'),m.apply_translation([0,19,s*30.8])
        x = 15.7*s
        for j in range(-120,120):
            z = j/4
            for a,b in [(0,4),(10,14)]:
                yield 'red',block(x-.1,x+.1,a,b,z,z+.25)
            if j%12 in (0,1,10,11):
                yield 'apron',block(x-.1,x+.1,4,10,z,z+.25)
            else:
                for h in range(5,10):
                    yield 'string',block(x-.06,x+.06,h,h+.1,z,z+.25)
