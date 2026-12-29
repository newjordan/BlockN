"""Kumasi durbar — imagined Ghanaian timber parasol grandstands, metres Y up."""
from functools import lru_cache
from .garan import place
from .woolhall import block, cut_stock


def fork(w=.13):
    """Two pierced jaws close around a shouldered stem; one long locking bar."""
    if not .06 <= w <= .18:
        raise ValueError('bar half width')
    ys = [0,.6-w,.6+w,1.2]
    xs = [-1.2,-.97,-.57,-.32,-w,w,.32,.57,.97,1.2]
    for zs in ([-1.2,-.32,0],[0,.32,1.2]):
        def keep(i,j,k):
            pocket = 3<=i<=5 and abs(zs[k]+zs[k+1])<.4
            return not pocket and not (j==1 and i in (1,4,7))
        jaw = cut_stock(xs,ys,zs,keep)
        # Shear the outer perforations into paired chevrons.
        x,y,_ = jaw.vertices.T
        edge = (abs(x)>.5)&(abs(x)<1)&(y>0)&(y<1.2)
        y[edge] += .8*(abs(x[edge])-.77)
        yield 'jaw',jaw
    yield 'stem',cut_stock([-.55,-.32,-w,w,.32,.55],[-2,*ys],[-.55,-.32,.32,.55],
                           lambda i,j,k: not j or (k==1 and 1<=i<=3 and not (i==j==2)))
    yield 'bar',block(-w,w,.6-w,.6+w,-1.5,1.5)


def facet(a,b,u,v,y,t):
    """Project a radial interval onto the square eave; u,v are fractions of half width."""
    m = block(a,b,y,y+t,u,v)
    x,h,z = m.vertices.T
    z *= x
    h -= .625*(x-1.2)
    return m


def fan(phase):
    for i in range(-4,5):
        yield 'rib',facet(1.2,6,i/5-.04,i/5+.04,2.6,.4)
    for j in range(12):
        a = 1.2+.4*j
        for i in range(-6,6):
            n = abs(2*i+1)//2
            tone = ('straw','honey','ochre')[(n+j//2+phase)%3]
            if j in (3,9) or (j in (4,8) and n%2):
                tone = ('lake','red','ebony')[phase]
            yield 'tile_'+tone,facet(a,a+.4,i/6,(i+1)/6,3,.16)
    # Compression strut: level end cuts between jaw and underside of rib.
    m = block(.96,1.19,1.2,2.6,-.085,.085)
    x,y,_ = m.vertices.T
    top = y>2
    x[top] += 1.5
    y[top] -= .625*(x[top]-1.2)
    # At this slope the outer end must remain above the jaw.
    yield 'strut',m
    for i in range(-12,12):
        z = i*.5
        yield ('red','gold','lake','cream')[(i+phase)%4],facet(5.89,6,z/6,(z+.5)/6,2.18-.11*(i%3),.22+.11*(i%3))
    yield 'rim',facet(5.89,6,-1,1,2.4,.2)


@lru_cache(None)
def crown(phase):
    stock = list(fork())
    for j in range(7):
        a = .78+.12*(j%2)
        stock.append(('gold' if j%2 else 'ebony',block(-a,a,1.2+j*.2,1.4+j*.2,-a,a)))
    stock.append(('boss',block(-1.2,1.2,2.6,3.16,-1.2,1.2)))
    for j in range(9):
        a = .96-.1*j
        stock.append(('gold',block(-a,a,3.16+j*.28,3.44+j*.28,-a,a)))
    for q in range(4):
        stock.extend(place(fan(phase),0,0,q))
    return stock


def tree(x,z,h,phase):
    for role,m in crown(phase):
        yield role,m.copy().apply_translation([x,h,z])
    yield 'trunk',block(x-.55,x+.55,2.52,h-2,z-.55,z+.55)
    yield 'ishi',block(x-.9,x+.9,0,.6,z-.9,z+.9)
    for i in range(8):
        a = .61+.06*(i%2)
        yield ('red','gold')[i%2],block(x-a,x+a,.6+i*.24,.84+i*.24,z-a,z+a)


def stand():
    for j in range(12):
        z = j*.5
        for s in (-1,1):
            a,b = sorted([s*1.35,s*5.95])
            yield 'earth',block(a,b,0,.23*(j+1),z,z+.5)
            yield 'seat',block(a,b,.23*(j+1),.23*(j+1)+.09,z,z+.5)
        if j>=2:
            yield 'cream',block(-1.35,1.35,0,.23*(j-1),z,z+.5)
    for i in range(-24,24):
        x = i*.25
        yield ('cream','red','ebony','gold')[abs(i//2)%4],block(x,x+.25,0,4.4,6,6.12)


def members():
    yield 'earth',block(-45,45,-1,0,-46,46)
    for i in range(-3,4):
        for j in range(-3,4):
            if abs(i)<3 and j<3:
                continue
            yield from tree(12*i,12*j,9+j+max(0,4-2*abs(i)),(i+j)%3)
            turn = 0 if j==3 else (1 if i<0 else 3)
            yield from place(stand(),12*i,12*j,turn)
    for i in range(-1,2):
        for j in range(2):
            yield from tree(12*i,12*j,16+3*j-3*abs(i),j+1)
    for j in range(-42,-6):
        for i in range(-12,12):
            yield ('red','gold','lake','ebony')[(abs(i)+j%6//3)%4],block(i*.4,i*.4+.4,0,.03,j,j+1)
