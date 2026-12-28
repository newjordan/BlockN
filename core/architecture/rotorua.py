"""Rotorua lakeside waka courts. Imagined architecture, abstract pierced relief.
Closed flax envelopes represent lashings after tying, not elastic fibres. Y up.
"""
import numpy as np
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock


def cradle():
    """Twin stitches through separate keel cheeks and a transverse sleeper."""
    slots = [-.24,-.14,.14,.24]
    yield 'sleeper',cut_stock([-2,-.45,-.35,.35,.45,2],[1,1.6],[-.4,*slots,.4],
                              lambda i,j,k: not (i in (1,3) and k in (1,3)))
    for side in (-1,1):
        xs = sorted(side*x for x in (0,.35,.45,.6))
        yield 'port' if side<0 else 'starboard',cut_stock(xs,[1.6,2.2,2.3],[-1,*slots,1],
            lambda i,j,k: k not in (1,3) or (i!=1 and (not j or i==1+side)))
    for z in slots[::2]:
        yield 'flax',cut_stock([-.45,-.35,.35,.45],[.9,1,2.2,2.3],[z,z+.1],
                              lambda i,j,k: i!=1 or j!=1)


def waka():
    for z in range(-16,17,2):
        yield from place(cradle(),0,z)
        for x in (-1.5,1.5):
            yield 'foot',block(x-.3,x+.3,0,1,z-.4,z+.4)
    for i in range(-21,21):
        def loft(a,b,h,t):
            m = block(a,b,h,h+t,i,i+1)
            x,y,z = m.vertices.T
            x *= 1-.94*(z/21)**4
            y += 3*np.maximum(abs(z)-17,0)**2/16
            return m
        yield 'sole',loft(-.8,.8,2.3,.18)
        for s in (-1,1):
            for j in range(7):
                a,b = sorted([s*.62,s*.8])
                m = loft(a,b,2.48+.25*j,.25)
                x,y,z = m.vertices.T
                x += s*(j+(np.arange(8)%4>=2))*.19*(1-.94*(z/21)**4)
                yield ('cream' if j==5 else 'red' if j==6 else 'strake'),m
        if i%2==0 and abs(i)<=16:
            seat = block(-1,1,3.73,3.88,i,i+.24)
            x,y,z = seat.vertices.T
            x *= (.62+.76*(y-2.48))*np.interp(z,[i,i+1],[1-.94*(u/21)**4 for u in (i,i+1)])
            yield 'seat',seat
    for s in (-1,1):
        z = s*21
        yield 'red',block(-.14,.14,5.3,9,*sorted((z,z+s*.45)))


def pitch(x,z):
    return 17-.8*np.abs(x)


def hall():
    yield from waka()
    for i in range(-22,22):
        yield 'board',block(i/2,(i+1)/2,-.35,0,-31,31)
    for z in range(-28,29,4):
        yield 'tie',block(-9,9,9.1,9.8,z-.32,z+.32)
        yield 'king',block(-.32,.32,9.8,16.744,z-.28,z+.28)
        for a,b in [(-.32,0),(0,.32)]:
            cap = block(a,b,16.744,17.5,z-.28,z+.28)
            x,y,_ = cap.vertices.T
            y[y>17] -= .8*abs(x[y>17])
            yield 'cap',cap
        for s in (-1,1):
            x = 8.5*s
            yield 'red',block(x-.48,x+.48,0,9.1,z-.48,z+.48)
            yield slope('brace',*sorted((s*.32,s*11)),z-.28,z+.28,pitch,.5)
            if z<28:
                for j in range(12):
                    u = z+.5+.25*j
                    yield 'cream' if j%3 else 'ebony',block(x-.13,x+.13,0,7,u,u+.18)
                yield 'rail',block(x-.24,x+.24,7,7.4,z+.48,z+3.52)
    for s in (-1,1):
        for j in range(11):
            a,b = sorted((j*s,(j+1)*s))
            yield slope('purlin',a,b,-32,32,lambda x,z:pitch(x,z)+.5,.18)
            for k in range(-128,128):
                yield slope('reed' if (j+k)%4 else 'rush',a,b,k/4,(k+1)/4,
                            lambda x,z:pitch(x,z)+.68,.32)
            for end in (-32.6,32):
                m = cut_stock(np.linspace(a,b,6),[-1,-.6,-.2,.2,.6,1],[end,end+.6],
                    lambda i,h,k: not ((i==2 and h in (1,2,3)) or (h==2 and i in (1,3))))
                m.vertices[:,1] += pitch(m.vertices[:,0],0)
                yield 'red',m
                yield slope('cream',a,b,end-.06,end,lambda x,z:pitch(x,z)+.73,.14)
    for z in (-28,28):
        yield "mast",block(-.32,.32,0,9.1,z-.32,z+.32)
        yield "mast",block(-.3,.3,18.5,21,z-.3,z+.3)
    for a,b in [(-.36,0),(0,.36)]:
        yield slope("ebony",a,b,-32,32,lambda x,z:pitch(x,z)+1,.5)


def members():
    yield 'lake',block(-53,53,-3,-2.6,-51,48)
    for x,z,r in [(-27,6,.78),(0,0,1.2),(27,6,.78)]:
        yield from place(hall(),x,z,scale=r)
        for u in (-9,0,9):
            for v in range(-30,31,3):
                yield 'pile',block(x+r*u-.5,x+r*u+.5,-2.6,-.35*r,z+r*v-.5,z+r*v+.5)
