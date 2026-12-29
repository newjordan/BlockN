"""Hardanger Isring — imagined Norwegian open ice moot. Metres, Y up."""
from math import pi, cos, sin, tan
from .woolhall import block, cut_stock

N = 48
T = tan(pi/N)


def turn(m,n):
    a = 2*pi*n/N
    x,y,z = m.vertices.T
    x[:],z[:] = cos(a)*x+sin(a)*z,cos(a)*z-sin(a)*x
    return m


def bearing(draft=.05):
    """Reduced mast head in a closed collar; one transverse drifting oak key."""
    xs = [-.85,-.4,.4,.85]
    ys = [.5,12.8,13.28,13.52,14]
    zs = [-.85,-.4,-.14,.14,.4,.85]
    mast = cut_stock(xs,ys,zs,lambda i,j,k: (j==0 or i==1 and 1<=k<=3)
                     and not (j==2 and k==2))
    ring = cut_stock(xs,ys,zs,lambda i,j,k: j>0 and not (i==1 and 1<=k<=3)
                     and not (j==2 and k==2))
    key = block(-1.15,1.15,13.28,13.52,-.14,.14)
    for role,m in [('mast',mast),('collar',ring),('key',key)]:
        x,y,z = m.vertices.T
        y[abs(y-13.52)<1e-7] += draft*x[abs(y-13.52)<1e-7]
        yield role,m


def sector(a,b,h,d,u=-1,v=1,slope=0):
    m = block(u,v,h,h+d,a,b)
    x,y,z = m.vertices.T
    x *= T*z
    y += slope*(z-a)
    return m


def frame():
    for s in (-1,1):
        r = 38-10*s
        yield 'ishi',block(-1,1,0,.5,r-1,r+1)
        for role,m in bearing():
            yield role,m.apply_translation([0,0,r])
        # Separate cheeks pass face to face at midspan. Flat toes seat on the collar.
        m = cut_stock(sorted([0,s*.48]),[14,14.62],[-.85,.85,14],lambda *args: True)
        x,y,z = m.vertices.T
        tip = z==14
        z[tip] -= y[tip]-14
        y[tip] += 7.95
        z[:] = r+s*z
        if s<0:
            m.invert()
        yield 'scissor',m
        for a,b,h in [(0,13,26.5),(0,6,30.5)]:
            m = block(-.32,.32,h-.55,h,a,b)
            x,y,z = m.vertices.T
            y -= z
            z[:] = 38+s*z
            if s<0:
                m.invert()
            yield 'rafter',m
        yield 'board',block(-.32,.32,22.5,25.95,38+s*4-.26,38+s*4+.26)


def roof(n):
    for h,rows in [(26.5,26),(30.5,12)]:
        for j in range(-rows,rows):
            for i in range(8):
                role = ('slate','blue','sea','slate','snow')[(i*3+n+j*j)%5]
                yield role,sector(38+j/2,38+(j+1)/2,h-abs(j)/2,.15,
                                  i/4-1,(i+1)/4-1,1 if j<0 else -1)
        for s in (-1,1):
            r = 38+s*rows/2
            yield 'gold',sector(r-.12,r+.12,h-rows/2-.65,.65)
    yield 'ridge',sector(37.7,38.3,30.5,.7)
    if n%4==0:
        for s in (-1,1):
            for i in range(10):
                a = 38+s*(.2+.06*i*i)
                m = block(-.36,.36,31.2+i*.55,31.75+i*.55,a-.65,a+.65)
                x,y,z = m.vertices.T
                z += s*.06*(2*i+1)*(y-31.2-i*.55)/.55
                yield 'red',m
            for i in range(2):
                yield 'gold',block(-.4,.4,36.7+i,37.05+i,38+s*7-1.5,38+s*7+1.5)
            yield 'red',block(-.5,.5,37.05,37.7,38+s*6-.7,38+s*6+.7)
            yield 'gold',block(-.55,.55,37.27,37.55,38+s*6-.14,38+s*6+.14)


def bay(n):
    yield from frame()
    yield from roof(n)
    yield 'ice',sector(.01,27,0,.12)
    for j in range(18):
        a = 29+j
        h = .4+j*.48
        yield 'riser',sector(a,a+1,0,h)
        if n%4:
            for i in range(6):
                yield 'bench',sector(a+.55,a+.95,h,.35,i/3-.98,i/3-.69)
        else:
            yield 'tread',sector(a,a+.5,h,.24)
    for i in range(14):
        if n%4==0 and 3<=i<11:
            continue
        yield 'pine',sector(49,49.24,0,13,i/7-1,(i+1)/7-1)
        yield 'red' if i%2 else 'gold',sector(49.24,49.34,10,2,i/7-.97,(i+1)/7-1.03)


def members():
    for n in range(N):
        for role,m in bay(n):
            yield role,turn(m,n)
