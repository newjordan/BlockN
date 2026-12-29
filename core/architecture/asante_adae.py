"""Adae festival court, a speculative Asante parasol in timber (Y up, m)."""
from .kigumi import block
from .woolhall import cut_stock
from .garan import place


def fork():
    """Opposite driving directions; flat soles bear on an uncut lintel."""
    # Constant slope across each window (also at its two jambs).
    def shape(m):
        x,y,z = m.vertices.T
        lip = y == .8
        y[lip] += .09*(2*(x[lip]>0)-1)*z[lip]
        return m
    yield 'crotch',shape(cut_stock([-.5,-.34,-.14,.14,.34,.5],[-1,0,.6,.8,1],
        [-.5,-.26,.26,.5],lambda i,j,k: not j or k!=1 and not (j==2 and i in (1,3))))
    yield 'lintel',block(-.74,.74,0,.6,-.26,.26)
    for x,r in [(-.24,'jade'),(.24,'amber')]:
        yield r,shape(block(x-.1,x+.1,.6,.8,-.82,.82))


def facet(a,b,u,v,h,t):
    """One trapezoidal strip of the south hip, widths in chord fractions."""
    m = block(u,v,h,h+t,-b,-a)
    x,y,z = m.vertices.T
    x[:] *= -z
    y[:] += .75*z
    return m


def canopy(r,h):
    bottom = r-2 if r>3 else .25
    n = 4*(r+2)
    peak = h+.75*r+1.16
    for turn in range(4):
        for j in range(n):
            a,b = 2*j/n-1,2*(j+1)/n-1
            if j%2==0:
                yield from place([('rib',facet(bottom,r+2,a,a+.7/n,peak,.18))],0,0,turn)
            for k in range(9):
                d = (r+2-bottom)/9
                role = ('straw','reed','honey')[(j+2*k)%3] if k<8 else 'gold'
                yield from place([(role,facet(bottom+k*d,bottom+(k+1)*d,a,b,peak+.18,.12))],0,0,turn)
            for k in range(4):
                role = ('black','gold','red','cream')[(abs(j%8-4)+k)%4]
                y = peak-.75*(r+2)-.16*(k+1)
                yield from place([(role,block(a*(r+2),b*(r+2),y,y+.16,-r-2,-r-1.9))],0,0,turn)
    if r==3:
        yield 'gold',block(-.25,.25,peak-.1875,peak+1.6,-.25,.25)
        for j,w in enumerate((.45,.65,.5,.3,.15)):
            yield 'gold',block(-w,w,peak+1.6+j*.3,peak+1.9+j*.3,-w,w)


def pavilion():
    yield 'earth',block(-10,10,0,.78,-10,10)
    for i in range(40):
        yield 'board',block(-10,10,.78,1,i*.5-10,i*.5-9.5)
    for j in range(5):
        yield 'tread',block(-4,4,0,.2*(j+1),-12.5+.5*j,-12+.5*j)
    for r,h,base in [(9,9,1),(6,14,9.6),(3,19,14.6)]:
        for z in (-r,r):
            yield 'span',block(-r+.74,r-.74,h,h+.6,z-.26,z+.26)
            for x in (-r,r):
                for role,m in fork():
                    yield role,m.apply_translation([x,h,z])
                yield 'post',block(x-.4,x+.4,base,h-1,z-.4,z+.4)
                for j in range(7):
                    w = .5-.025*(j%3)
                    y = h-2.05+.15*j
                    yield ('red','black','gold')[j%3],cut_stock([x-w,x-.4,x+.4,x+w],
                        [y,y+.15],[z-w,z-.4,z+.4,z+w],lambda i,j,k:i!=1 or k!=1)
        for x in (-r,3-r,r-3,r) if r>3 else (-r,0,r):
            end = r-(.5 if abs(x)==r else .26)
            yield "joist",block(x-.4,x+.4,h,h+.6,-end,end)
        # Square curb with pitched upper arris matching underside of hip.
        for turn in range(4):
            m = block(-1,1,h+.6,h+1,-r+.5,-r+.75)
            x,y,z = m.vertices.T
            x[:] *= -z
            top = y>h+.6
            y[top] = h+1.16+.75*(r+z[top])
            yield from place([('curb',m)],0,0,turn)
        yield from canopy(r,h)
    for i in range(3):
        yield 'red',block(-5+i,5-i,1+i*.2,1.2+i*.2,2+i,8-i*.3)
    for x in range(-6,7,3):
        z = 5 if not x else -2
        y = 1.6 if not x else 1
        for j,w in enumerate((1,.65,.4,.55)):
            yield 'black',block(x-w,x+w,y+.25*j,y+.25*(j+1),z-.48,z+.48)
        for j in range(12):
            m = block(-1+j/6,-1+(j+1)/6,y+1,y+1.18,z-.55,z+.55)
            m.vertices[:,1] += .38*m.vertices[:,0]**2
            yield 'gold',m.apply_translation([x,0,0])


def members():
    yield 'ground',block(-43,43,-1,0,-43,43)
    stock = list(pavilion())
    for i in (-1,0,1):
        for j in (-1,0,1):
            if i==0 and j==-1:
                continue
            scale = 1.45 if i==j==0 else .8 if i*j else 1
            turn = 3 if i<0 else 1 if i>0 else 0
            for role,m in stock:
                yield from place([(role,m.copy())],31*i,31*j,turn,scale)
