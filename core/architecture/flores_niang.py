"""Seven Mbaru Niang inspired council cones, Flores. Interpretive pegged frame, Y up."""
from math import cos, sin, pi, tan
from trimesh.transformations import rotation_matrix
from .woolhall import block, cut_stock


LEVELS = (6,12,18,24)


def radius(y):
    t = (30-y)/27
    return 1+11*t+4*t*t


def axis(stock, cross):
    if cross:
        stock.vertices[:,[0,2]] = stock.vertices[:,[2,0]]*[-1,1]
    return stock


def king(draft=.032):
    """One unspliced mast; successive diaphragms alternate their thrust axes."""
    if not 0 <= draft < .08:
        raise ValueError('pin draft')
    grid = [-.75,-.32,-.12,.12,.32,.75]
    levels = [0]+[h+d for h in LEVELS for d in (-.8,-.52,-.28,0)]+[32]

    def keep(i,j,k):
        if j%4==0:
            return True
        if j//4%2:
            i,k = k,i
        return k in (0,4) and not (j%4==2 and i==2)

    def taper(m,h,cross):
        x,y,z = m.vertices.T
        for d,s in ((-.52,1),(-.28,-1)):
            mask = y==h+d
            y[mask] += s*draft*(-x if cross else z)[mask]
        return m

    mast = cut_stock(grid,levels,grid,keep)
    for n,h in enumerate(LEVELS):
        cross = n%2
        taper(mast,h,cross)
        r = radius(h)-.9
        tie = cut_stock([-r,-.12,.12,r],[h-.8,h-.52,h-.28,h],[-.32,.32],
                        lambda i,j,k: i!=1 or j!=1)
        pin = cut_stock([-.12,.12],[h-.52,h-.28],[-1.1,-.75,-.32,.32,.75,1.1],lambda *p: True)
        yield 'tie',taper(axis(tie,cross),h,cross)
        yield 'drift',taper(axis(pin,cross),h,cross)
    yield 'mast',mast


def sector(a,b,y,h,n,top=0):
    """Mitred annular course, optional radial offset at upper edge."""
    m = block(a,b,y,h,-1,1)
    x,v,z = m.vertices.T
    x[v==h] += top
    z *= x*tan(pi/n)
    return m


def house():
    yield from king()
    for j in range(48):
        turn = rotation_matrix(2*pi*j/48,[0,1,0])
        def lay(m):
            return m.apply_transform(turn)
        yield 'base',lay(sector(.8,15,.8,1,48))
        yield 'foot',lay(block(12,13,0,.8,-.46,.46))
        if j not in (10,11,12,13,14):
            yield 'wall',lay(sector(13,13.3,1,4.6,48))
            yield 'stud',lay(block(13.3,13.56,1,4.6,-.1,.1))
        for n,h in enumerate(LEVELS):
            r = radius(h)-.9
            if j%12==6*n%12:
                yield 'prop',lay(block(r-.58,r-.1,1,h-.8,-.23,.23))
            yield 'rim',lay(sector(r,r+.3,h-.8,h,48))
            if j not in (8,9,10):
                for k in range(5):
                    w = (r-1.1)/5
                    yield 'reed',lay(sector(1.1+k*w,1.1+(k+1)*w,h,h+.15,48))
        for k in range(36):
            y = 3+.75*k
            r = radius(y)
            shift = radius(y+.75)-r
            if j%3==0:
                yield 'rib',lay(sector(r-.6,r-.3,y,y+.75,128,shift))
            if k%2==0:
                yield 'hoop',lay(sector(r-.3,r,y,y+.16,48,shift*.16/.75))
            if k<4 and 10<=j<=14:
                continue
            role = ('straw','rush','palm','rush','straw')[(j*7+k*3)%5]
            if k%3==0:
                yield "fringe",lay(sector(r+.45,r+.68,y,y+.28,48,shift*.28/.75-.22))
            yield role,lay(sector(r,r+.45,y,y+.75,48,shift))
        yield 'cap',lay(sector(.76,1.45,30,31,48,-.02))
    for k in range(5):
        yield 'tread',block(-2,2,0,.2*(k+1),-17.45+k*.5,-16.95+k*.5)


def members():
    stock = list(house())
    for i in range(-3,4):
        a = i*pi/4
        scale = 1 if not i else .78
        for role,m in stock:
            yield role,m.copy().apply_scale(scale).apply_transform(rotation_matrix(a,[0,1,0])).apply_translation([39*sin(a),0,39*(cos(a)-1)])
    for j in range(48):
        turn = rotation_matrix(j*pi/24,[0,1,0])
        for k in range(5):
            yield 'ishi',sector(.1,10-k,0.35*k,.35*(k+1),48).apply_transform(turn).apply_translation([0,0,-39])
