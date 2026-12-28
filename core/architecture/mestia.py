"""Mestia festival court. Speculative Georgian timber interpretation, Y up in metres."""
from math import pi
from .hida_school import rotation
from .kigumi import block
from .woolhall import cut_stock


def corbel():
    """Drop the longer arm over two stops, drive a transverse oak spline."""
    x = [4,4.5,4.9,5.4,5.6,6.2,6.6,7,8]
    y = [0,.22,.32,.52,.64,.86]
    levels = [2,4,2,2,2,1,2,0]
    for lower in (True,False):
        def keep(i,j,k):
            return not (i==7 and j==0) and (j<levels[i])==lower and not (i==3 and j in (1,2))
        yield 'heel' if lower else 'hook',cut_stock(x,y,[-.21,.21],keep)
    yield 'spline',block(5.4,5.6,.22,.52,-.36,.36)


def face(n,links):
    yield 'post',block(5.5,6,0,5*n,-6,-5.5)
    for z in (-3,0,3):
        yield 'post',block(5.5,6,0,5*n,z-.22,z+.22)
    for k in range(n):
        y = k*5
        yield 'sill',block(4,5.5,y+3.68,y+4.04,-4,4)
        for z in (-3,0,3):
            yield 'spur',block(4,5.5,y+3.24,y+3.68,z-.19,z+.19)
        for z in (-3.65,-1.5,1.5,3.65):
            for role,m in corbel():
                yield role,m.apply_translation([0,y+4.04,z])
        for j in range(4):
            z = -5.5 if not j else 3*j-6+.22
            b = 5.5 if j==3 else 3*j-3-.22
            yield 'landing',block(5.5,6,y+4.9,y+5,z,b)
            if j in (1,2) and (k==0 or k==n-1 or (links and k==2)):
                continue
            for t in range(12):
                if t in (5,6,7):
                    for a,d in [(z,z+.7),(b-.7,b)]:
                        yield 'log',block(5.65,5.91,y+t*.3,y+t*.3+.3,a,d)
                else:
                    yield 'log',block(5.65,5.91,y+t*.3,y+t*.3+.3,z,b)
        # Pinwheel floor corners: each side owns its clockwise return.
        for j in range(16):
            x = 4+j*.25
            yield 'board',block(x,x+.25,y+4.9,y+5,-8 if x>=6 else -5.5,6 if x>=6 else 4)
        yield 'edge',block(7.55,7.9,y+4.55,y+4.9,-8,-3.86)
        yield 'edge',block(7.55,7.9,y+4.55,y+4.9,3.86,7.55)
        if k<n-1:
            for j in range(40):
                z = -8+j*.4
                if links and k==1 and -2<=z<2:
                    continue
                yield 'pale',block(7.72,7.86,y+5,y+6.1,z,z+.12)
                yield 'rail',block(7.67,7.92,y+6.1,y+6.26,z,z+.4)
    top = n*5
    for z in (-5,-2.7,0,2.7):
        yield "crown",block(5.05,5.35,top,top+1.72,z-.15,z+.15)
    yield "plate",block(5,5.4,top+1.72,top+1.96,-5.4,5)
    for j in range(24):
        r = .25+j*.375
        for t in range(20):
            m = block(r,r+.375,top+5,top+5.16,t/10-1,t/10-.9)
            m.vertices[:,2] *= m.vertices[:,0]
            m.vertices[:,1] -= m.vertices[:,0]*.5
            yield 'ridge' if not t else 'kawara',m
    for s in (-.94,-.5,0,.5,.94):
        m = block(.25,9.25,top+4.66,top+5,s-.04,s+.04)
        m.vertices[:,2] *= m.vertices[:,0]
        m.vertices[:,1] -= m.vertices[:,0]*.5
        yield 'rafter',m


def tower(n,links):
    yield 'ishi',block(-7,7,-1,0,-7,7)
    for i in range(4):
        for role,m in face(n,i in links):
            yield role,m.apply_transform(rotation(i*pi/2))
    for k in range(n):
        y = 5*k
        for j in range(32):
            x = -4+j/4
            for a,b in [(-4,-1),(1,4)]:
                yield 'board',block(x,x+.25,y+4.9,y+5,a,b)
        for j in range(25):
            x = -4+j*.32
            yield 'tread',block(x,x+.32,y+.2*j,y+.2*j+.2,-1,1)
        for z in (-1.12,1.12):
            m = block(-4,4,y,y+.32,z-.12,z+.12)
            m.vertices[:,1] += (4+m.vertices[:,0])*.625
            yield 'stringer',m
    yield 'gold',block(-.25,.25,5*n,5*n+7,-.25,.25)


def members():
    yield 'ishi',block(-51,51,-3,-1,-31,31)
    yield 'approach',block(-33,33,-1,0,-31,13)
    sites = [(x,20,10-abs(x)//10) for x in range(-40,41,20)]
    sites += [(x,z,n) for x in (-40,40) for z,n in [(0,5),(-20,7)]]
    for x,z,n in sites:
        links = [i for i,(a,b) in enumerate([(20,0),(0,20),(-20,0),(0,-20)])
                 if any((x+a,z+b)==p[:2] for p in sites)]
        for role,m in tower(n,links):
            yield role,m.apply_translation([x,0,z])
        for i in set(links)&{0,1}:
            def span(*args):
                return block(*args).apply_transform(rotation(i*pi/2)).apply_translation([x,0,z])
            for j in range(20):
                yield 'board',span(8+j*.2,8.2+j*.2,9.8,10,-2,2)
            for s in (-1.8,1.8):
                yield 'beam',span(7,13,9.4,9.8,s-.13,s+.13)
                yield 'rail',span(8,12,11.1,11.26,s-.1,s+.1)
                for j in range(10):
                    yield 'pale',span(8+j*.4,8.12+j*.4,10,11.1,s-.07,s+.07)
