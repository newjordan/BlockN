"""Stirling-inspired royal burgh. Five oak halls; metres, Y up, not a survey."""
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .hammerbeam import bow, slope
from .woolhall import cut_stock


def pendant():
    """Assembled drawbore: square pegs bend down 8 mm into offset tongue holes."""
    x = [5.2,5.45,5.6,5.74,6.06,6.2,6.35,11]
    z = [-.38,-.19,-.11,.11,.19,.38]
    y = [11,11.34,11.48,11.9]
    def draw(m):
        v = m.vertices
        mask = (v[:,1]>11.3)&(v[:,1]<11.5)
        v[mask,1] -= .008*np.clip((.19-abs(v[mask,2]))/.08,0,1)
        return m
    yield 'hammer',draw(cut_stock(x,y,z,lambda i,j,k:
        not (1<=i<=5 and 1<=k<=3 or i in (2,4) and j==1)))
    yield 'pendant',draw(cut_stock([5.32,*x[1:-1],6.48],[9.65,*y],z,
        lambda i,j,k:j==0 or 1<=i<=5 and 1<=k<=3 and not (i in (2,4) and j==2)))
    for i in (2,4):
        yield 'peg',draw(cut_stock(x[i:i+2],y[1:3],[-.55,*z,.55],lambda *p:True))


def flank():
    yield from pendant()
    for i,w in enumerate((.15,.32,.44,.64,.51)):
        yield 'gilt' if i%2 else 'boss',block(5.9-w,5.9+w,8.65+i*.2,8.85+i*.2,-w*.73,w*.73)
    yield 'standard',block(10.35,11,0,11,-.35,.35)
    yield "corbel",block(9.72,10.35,4.45,5,-.31,.31)
    yield from bow(6.6,5,3.75,6,.47,0)
    post = block(6.4,7,11.9,16,-.29,.29)
    post.vertices[:,1] = np.where(_V,22.9-post.vertices[:,0],11.9)
    yield 'queen',post
    yield from bow(.3,11.9,6.1,7,.48,0)
    yield 'principal',slope(0,11,22.9,.66,-.32,.32)
    for i in range(8):
        a = 7.18+.4*i
        yield 'tracery',solid(
            np.column_stack((a+.11*_U,11.9+_V*(11-a-.11*_U),.16*_W-.08)))


def hall(r):
    yield 'floor',block(-11,11,-.42,0,-r-1,r+1)
    for z in range(-r,r+1,4):
        yield 'collar',block(-3.42,3.42,18.9,19.48,z-.29,z+.29)
        yield 'king',block(-.3,.3,17.7,18.9,z-.23,z+.23)
        for s in (-1,1):
            for role,m in flank():
                yield role,m.apply_scale([s,1,1]).apply_translation([0,0,z])
    for s in (-1,1):
        def side(role,a,b,c,d,e,f):
            return role,block(a,b,c,d,e,f).apply_scale([s,1,1])
        for z in range(-r,r,4):
            yield side('ochre',11,11.4,0,4,z,z+4)
            yield side('ochre',11,11.4,10,12,z,z+4)
            for j in range(6):
                a = z+.5*j+.5
                yield side('glass',11.1,11.2,4,10,a,a+.5)
                yield side('mullion',11,11.44,4,10,a-.05,a+.05)
            for a in (z,z+3.5):
                yield side('ochre',11,11.4,4,10,a,a+.5)
            for h in (6,8):
                yield side('bar',11.2,11.43,h,h+.1,z+.5,z+3.5)
        for a in range(0,11,2):
            yield 'purlin',slope(a,a+.34,23.56,.34,-r-1,r+1).apply_scale([s,1,1])
        for j in range(-2*r-2,2*r+2):
            for i in range(12):
                yield ('slate','blue','lead')[(j*j+i+j*i)%3],slope(i,i+1,23.9,.18,j/2,j/2+.5).apply_scale([s,1,1])
        for end in (-1,1):
            for i in range(11):
                y = 24.2-i
                yield side('ochre',i,i+1,5 if i<2 else 0,y,*sorted([end*(r+.4),end*(r+.94)]))
                yield side('coping',i,i+1,y,y+.24,*sorted([end*(r+.33),end*(r+1)]))
                if i<2:
                    yield side('glass',i+.08,i+.92,9,19,*sorted([end*(r+.94),end*(r+.97)]))
    for z in (-r,0,r):
        yield 'staff',block(-.1,.1,24,29,z-.1,z+.1)
        for j in range(10):
            yield 'scarlet' if j not in (3,4) else 'gilt',block(0,2.8-.21*j,27+j*.18,27.18+j*.18,z-.04,z+.04)


def members():
    yield 'green',block(-54,54,-1,-.42,-52,52)
    for x,z in [(0,0),(-34,23),(34,23),(-34,-23),(34,-23)]:
        for role,m in hall(32 if not x else 16):
            yield role,m.apply_translation([x,0,z])
