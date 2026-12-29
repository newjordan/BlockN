"""Zunft — speculative Transylvanian Saxon guild alarm court. Y up, metres."""
from math import pi
import numpy as np
from .woolhall import block, cut_stock
from .huanghe import turn
from .ripoll_seny import bell


def seat(draft=.1):
    """Shouldered oak king pendant. Twin sunken cogs flank the mortise;
    a cross wedge draws both teeth down against their beds."""
    if not .04 <= draft <= .18:
        raise ValueError('wedge slope')
    x = [-.5,-.24,.24,.5]
    z = [-1,-.85,-.55,-.36,-.18,.18,.36,.55,.85,1]
    def tooth(k):
        return k in (1,7)
    yield 'tie',cut_stock(x,[0,.68,.94],[-6,*z,6],lambda i,j,k:not (
        i==1 and 4<=k<=6 or j==1 and tooth(k-1)))
    king = cut_stock(x,[-2,-.32,0,.68,.94,1.64,7.34],z,
        lambda i,j,k:j==4 or j==5 and 2<=k<=6 or j==3 and tooth(k)
        or i==1 and 3<=k<=5 and j<=3 and not(j==1 and k==4))
    key = cut_stock([-.91,*x,.91],[-.32,0],[-.18,.18],lambda *_:True)
    for role,m in [('pendant',king),('key',key)]:
        u,v,_ = m.vertices.T
        mask = v==-.32
        v[mask] += draft*u[mask]
        yield role,m


def bent(scale):
    for role,m in seat():
        yield role,m.apply_translation((0,16,0))
    for role,m in bell(scale):
        if role not in ('hanger','yoke'):
            yield role,m.apply_translation((0,4,-27))
    for s in (-1,1):
        d = 5.5*s
        yield 'oak',block(-.39,.39,0,16,d-.39,d+.39)
        for y in (4,12):
            m = block(-.22,.22,y,y+3.99,d-.18,d+.18)
            m.vertices[:,2] -= s*(.57+.67*(m.vertices[:,1]-y))
            yield 'knee',m
        m = block(-.36,.36,16.94,17.42,*sorted((s*.55,s*6)))
        m.vertices[:,1] += 6-abs(m.vertices[:,2])
        yield 'rafter',m


def gallery():
    for i in range(-5,6):
        for role,m in bent(1.35-.13*abs(i)):
            if i==0 and role=='oak':
                m.vertices[m.vertices[:,1]==0,1] = 8.32
            if i==0 and role=='knee' and m.bounds[0,1]<8:
                continue
            yield role,m.apply_translation((5*i,0,0))
    yield 'floor',block(-30,30,7.99,8.32,-6,6)
    for s in (-1,1):
        for y in (0,4,8.32,9.6,15.55):
            for a,b in ([(-30,-3),(3,30)] if y<8 else [(-30,30)]):
                yield 'band',block(a,b,y,y+.28,s*6-.12,s*6+.12)
        for i in range(-60,60):
            a = i*.5
            if s>0 and abs(a+.25)>3:
                yield 'lime',block(a,a+.5,0,7.99,5.91,6.07)
            yield 'board',block(a,a+.48,8.6,9.6,s*6-.09,s*6+.09)
            for j in range(18):
                m = block(a,a+.5,0,.14,*sorted((s*j*.4,s*(j+1)*.4)))
                m.vertices[:,1] += 23.42-abs(m.vertices[:,2])
                yield ('clay','oxide','rose','clay')[(j+i*3)%4],m
    yield 'ridge',block(-30,30,23.56,23.88,-.23,.23)


def spire(radius,base,height,n):
    for j in range(n):
        a,b = j/n,(j+1)/n
        r,R = [radius*(1-.98*t)**1.35 for t in (a,b)]
        for k in range(4):
            m = block(-1,1,base+height*a,base+height*b,.93,1)
            x,y,z = m.vertices.T
            width = np.where(y<base+height*b,r,R)
            x *= width*np.where(z<1,.93,1)
            z *= width
            yield from turn([(('slate','lead','slate','teal')[j%4],m)],k*pi/2)
    yield 'gold',block(-.17,.17,base+height,base+height+2,-.17,.17)


def tower(h):
    yield 'floor',block(-10,10,h-.55,h,-10,10)
    for k in range(4):
        def face():
            for i in range(-20,20):
                a = i/2
                for j in range(h//4):
                    if j<2 and abs(a+.25)<3: continue
                    role = 'glass' if j%2 and i%10 in (4,5) else 'lime'
                    yield role,block(a,a+.5,j*4,j*4+3.65,9.6,10)
            for y in range(0,h,4):
                for a,b in ([(-10,-3),(3,10)] if y==0 else [(-10,10)]):
                    yield 'band',block(a,b,y+3.65,y+4,9.6,10)
            for i in range(-9,10,3):
                yield 'oak',block(i-.24,i+.24,8 if i==0 else 0,h+5,9.12,9.6)
                for s in (-1,1):
                    m = block(i-.12,i+.12,h+2,h+5,9.65,9.96)
                    m.vertices[:,0] += s*(.12+.43*(m.vertices[:,1]-h-2))
                    yield 'knee',m
            for y in (h,h+1.5,h+5):
                yield 'gold' if y==h+1.5 else 'band',block(-10,10,y,y+.34,9.1,10)
            for i in range(-40,40):
                yield 'board',block(i/4,i/4+.23,h+.34,h+1.5,9.6,9.84)
        yield from turn(face(),k*pi/2)
        for role,m in spire(2.25,h+5.34,8,14):
            yield from turn([(role,m.apply_translation((8,0,8)))],k*pi/2)
    yield from spire(10,h+5.34,22,38)


def members():
    yield 'green',block(-56,56,-.6,0,-56,56)
    for k in range(4):
        for source,c in [(gallery(),0),(tower(24+4*(k%2)),40)]:
            shifted = ((r,m.apply_translation((c,0,40))) for r,m in source)
            yield from turn(shifted,k*pi/2)
    yield from tower(44)
