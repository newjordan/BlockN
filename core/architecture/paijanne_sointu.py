"""Päijänne Sointu — speculative Finnish lake concert fan. Y up, metres."""
from math import pi, cos, sin
from .kigumi import block
from .woolhall import cut_stock

STEP = pi/32


def rib(w=.22):
    """Hook scarf and captive heel in unsloped coordinates. Opposite drives
    flare away from the centre of the shoe; each pierces both cheeks.
    """
    if not .15 <= w <= .29:
        raise ValueError('key half width')
    scarf = [12,28,29,31,32,46]
    levels = [0,.7,1,1.3,2]
    def front(i,j):
        return j >= (0,1,2,1,4)[i]
    yield 'nose',cut_stock(scarf[:-1],levels,[-.36,.36],lambda i,j,k: front(i,j))
    xs = [46,47-w,47+w,49-w,49+w,50]
    def splay(m):
        x,y,z = m.vertices.T.copy()
        for c,s in [(47,-1),(49,1)]:
            sel = abs(x-c)<.5
            x[sel] += s*(.33*(y[sel]-1)+.24*z[sel]*(x[sel]-c))
        m.vertices[:,0] = x
        return m
    yield 'shoe',splay(cut_stock(xs,[-1,0,.56,1.44,2],[-.8,-.36,.36,.8],
                         lambda i,j,k: not (k==1 and j>0 or i in (1,3) and j==2)))
    def rear(i,j,k):
        if i<4:
            return not front(i+1,(0,0,1,2,3,3)[j])
        return not (i in (5,7) and 1<=j<=4)
    yield 'heel',splay(cut_stock(scarf[1:-1]+xs,[0,.56,.7,1,1.3,1.44,2],[-.36,.36],rear))
    for c,role in [(47,'ash'),(49,'birch')]:
        yield role,splay(block(c-w,c+w,.56,1.44,-1.13,1.13))


def rise(i,r):
    return 21+5*cos(i*STEP*8)+.44*(48-r)


def frame(i):
    for role,m in rib():
        m.vertices[:,1] += rise(i,m.vertices[:,0])
        yield role,m
    for r in [14,20,26,32,38,44,48]:
        top = rise(i,r)-(r==48) if r==48 or (r==14 and i%4==0) else max(0,(r-18)*.38)-(.62 if r==14 else .72)
        m = block(r-.62,r+.62,-5,top,-.52,.52)
        if top>13:
            x,y,_ = m.vertices.T
            y[y>0] += .44*(r-x[y>0])
        yield 'mast',m
    for j in range(28):
        yield 'raker',block(18+j,19+j,-.72+.38*j,.38*j,-.28,.28)
    yield 'sill',block(12,18,-.62,0,-.25,.25)


def panel(a,b,y,h,i=None):
    """Chord with exact radial end cuts; roof follows two neighbouring ribs."""
    m = block(a,b,y,y+h,-1,1)
    r,_,s = m.vertices.T.copy()
    m.vertices[:,0] = r*cos(STEP/2)
    m.vertices[:,2] = s*r*sin(STEP/2)
    if i is not None:
        m.vertices[:,1] += ((1-s)*rise(i,r)+(1+s)*rise(i+1,r))/2
    return m


def bay(i):
    for j in range(24):
        yield 'tread',panel(max(.01,j/2),(j+1)/2,-.18,.33)
    for j in range(160):
        a = 11+j/4
        yield ('copper' if j%8 else 'seam'),panel(a,a+.25,2,.21 if j%8 else .32,i)
    for j in range(40):
        yield 'gold' if j%5==0 else 'lining',panel(11+j,12+j,-.23, .23,i)
    for j in range(136):
        a = 12+j/4
        yield 'board',panel(a,a+.25,.38*max(0,j//4-6),.15)
    for j in range(28):
        r,y = 18+j,.38*j
        yield 'riser',panel(r+.93,r+1,y+.15,.38)
        if i%4==0:
            yield 'tread',panel(r+.5,r+.93,y+.15,.19)
            continue
        for d in (.15,.68):
            yield 'leg',panel(r+d,r+d+.1,y+.15,.36)
        yield 'seat',panel(r+.15,r+.78,y+.51,.1)
        yield 'red',panel(r+.78,r+.89,y+.51,.55)
    yield 'rail',panel(45.9,46,11.84,.16)
    for k in range(16):
        m = panel(45.94,45.98,10.79,1.05)
        m.vertices[:,2] = m.vertices[:,2]/44+(k-7.5)*.28
        yield 'spindle',m


def members():
    yield 'lake',block(-60,60,-6,-4,-28,58)
    # Orchestra apron and stepped ranks of square wooden resonators.
    for j in range(96):
        x = -12+j/4
        yield 'tread',block(x,x+.25,-.18,.15,-13,0)
        for k in range(3):
            z = -12.9+.45*k
            h = 5+3*k+8*cos((j+.5)*pi/24)**2
            yield 'pipe' if k!=1 else 'gold',block(x,x+.23,.15,h,z,z+.33)
            yield 'mouth',block(x,x+.23,h-1,h-.48,z+.33,z+.37)
    for x in range(-10,11,4):
        yield 'sill',block(x-.4,x+.4,-1,-.18,-13,0)
        for z in (-12,-7,-1):
            yield 'mast',block(x-.4,x+.4,-5,-1,z-.4,z+.4)
    for r in range(2,12,2):
        for i in range(0,33,4):
            x,z = r*cos(i*STEP),r*sin(i*STEP)
            yield 'mast',block(x-.3,x+.3,-5,-.18,z-.3,z+.3)
    for i in range(33):
        for stock,t in [(frame(i),i),(bay(i) if i<32 else (),i+.5)]:
            c,s = cos(t*STEP),sin(t*STEP)
            for role,m in stock:
                x,_,z = m.vertices.T.copy()
                m.vertices[:,0],m.vertices[:,2] = c*x-s*z,s*x+c*z
                yield role,m
