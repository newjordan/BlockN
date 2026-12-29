"""Coro — imagined Chiquitos music mission. Hybrid double hammer roof, not a survey."""
from math import cos, sin, tau
import numpy as np
from .woolhall import block, brace, cut_stock
from .garan import slope, place


def hammer(draft=.12):
    """Captured hammer post; two opposed slips share a single transverse chase."""
    x = [-.24,-.11,.11,.24]
    y = [0,.24,.56,.8]
    z = [-.4,-.19,.19,.4]
    yield 'hammer',cut_stock([-4,*x,.6],y,z,lambda i,j,k:
        not (k==1 and 1<=i<=3 or i==2 and j==1))
    yield 'punch',cut_stock([-.34,*x,.34],[-.2,*y[1:],2],z,lambda i,j,k:
        j==3 or k==1 and 1<=i<=3 and not (i==2 and j==1))
    for i in range(2):
        m = block(-.11,.11,.24+.16*i,.4+.16*i,-.7,.7)
        v = m.vertices
        seam = np.isclose(v[:,1],.4)
        v[seam,1] = .4+draft*v[seam,2]
        yield ('slip','lock')[i],m


def column(x,z,h):
    yield 'foot',block(x-.72,x+.72,0,.6,z-.72,z+.72)
    for y in (.6,h-1):
        for j,r in enumerate((.62,.55,.64,.57)):
            yield ('red','gold','green','gold')[j],block(x-r,x+r,y+j*.25,y+(j+1)*.25,z-r,z+r)
    # Four independently carved sectors of a full-turn shaft.
    for j in range(4):
        m = cut_stock([0,.49],np.linspace(1.6,h-1,49),[0,.49],lambda *_:True)
        u,y,v = m.vertices.T.copy()
        a = tau*(j/4+(y-1.6)/(h-2.6))
        m.vertices = np.column_stack((x+u*np.cos(a)-v*np.sin(a),y,z+u*np.sin(a)+v*np.cos(a)))
        yield ('cedar','umber')[j%2],m


def bent():
    yield from column(-10,0,12)
    yield from column(-16,0,10)
    for i in range(2):
        x,y = -6+i*4,12+i*2
        for role,m in hammer():
            if role=='punch' and i:
                top = m.vertices[:,1]==2
                m.vertices[top,1] += 1+.5*m.vertices[top,0]
            yield role,m.apply_translation((x,y,0))
        yield 'knee',brace(x-3.45,y-1.85,0,2.93,1.85)
    yield slope('haunch',-16,-10,-.29,.29,lambda x,z:17.4+.5*x,.6)
    yield slope('rafter',-18,0,-.32,.32,lambda x,z:18+.5*x,.48)


def choir():
    for z in (20,24,28,32):
        for x in (-6,0,6):
            yield from column(x,z,5.2)
        yield 'summer',block(-9.4,9.4,5.2,5.8,z-.25,z+.25)
    for j in range(76):
        x = -9.5+.25*j
        yield 'board',block(x,x+.249,5.8,6,19.75,32.25)
        yield 'baluster',block(x,x+.11,6,7.1,19.8,19.94)
    yield 'gold',block(-9.5,9.5,7.1,7.26,19.76,20)
    for s in (-1,1):
        for j in range(32):
            x = s*8
            yield 'tread',block(x-.95,x+.95,6*(j+1)/32-.16,6*(j+1)/32,9.75+j*.3125,10.0625+j*.3125)
        for d in (-1,1):
            x = s*8+d*.72
            yield slope('stringer',x-.1,x+.1,9.75,19.75,lambda x,z:.6*(z-9.75)-.3,.32)
    for j in range(-30,31):
        x = j*.21
        h = 4+4*(1-abs(j)/30)+1.4*cos(j*tau/20)
        yield 'pipe',block(x-.095,x+.095,6,6+h,29,29.3)
        yield 'gold',block(x-.1,x+.1,6+h,6.2+h,28.98,29.32)


def members():
    yield 'earth',block(-21,21,-.6,0,-37,35)
    for z in range(-32,33,4):
        for turn in (0,2):
            yield from place(bent(),0,z,turn)
    for s in (-1,1):
        for x,h in ((10,12),(16,10)):
            yield 'plate',block(s*x-.23,s*x+.23,h-.44,h,-32.5,32.5)
        for i in range(36):
            a,b = sorted((s*i*.5,s*(i+1)*.5))
            def pitch(x,z):
                return 18.48-.5*abs(x)
            yield slope('purlin',a+.14,b-.14,-34,34,pitch,.24)
            for j in range(204):
                z = -34+j/3
                yield slope(('clay','tile','tile')[(j+2*i)%3],a,b,z,z+.332,lambda x,z:pitch(x,z)+.24,.14)
        for z in range(-22,18,2):
            for x in (4*s,13*s):
                for d in (-2,2):
                    yield 'leg',block(x+d-.1,x+d+.1,0,.52,z-.2,z+.2)
                yield 'board',block(x-2.6,x+2.6,.52,.67,z-.25,z+.25)
                yield 'back',block(x-2.6,x+2.6,.67,1.14,z-.25,z-.13)
    yield from choir()
    # Painted tympanum recessed behind the open portico.
    for z in (-28,32):
        for i in range(-62,62):
            x = i*.25
            yield 'lime',block(x,x+.25,8,18-.5*max(abs(x),abs(x+.25)),z-.12,z+.12)
            if z>0 or abs(x+.125)>3:
                yield 'ochre',block(x,x+.25,0,8,z-.12,z+.12)
        for j in range(72):
            a = tau*j/72
            m = block(-.09,.09,1.3,4 if j%2 else 3,z-.36,z-.12)
            u,v,_ = m.vertices.T.copy()
            m.vertices[:,0] = u*cos(a)-v*sin(a)
            m.vertices[:,1] = 12.4+u*sin(a)+v*cos(a)
            yield ('red','gold','green')[j%3],m
