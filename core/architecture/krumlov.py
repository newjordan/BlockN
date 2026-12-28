"""Český Krumlov-inspired theatre fantasy. Metres, Y up; stage to the north (+Z)."""
from math import pi, sin, cos, tan
from trimesh.transformations import rotation_matrix
from .akita import rod
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def chariot(height):
    # A transverse draw pin crosses both cheeks and the through heel.
    yield 'bed',cut_stock([-1.6,-.19,-.08,.08,.19,1.6],[1.5,1.71,1.87,2],[-.5,-.15,.15,.5],
                          lambda i,j,k:i in (0,4) or (k!=1 and (j!=1 or i!=2)))
    yield 'pole',cut_stock(
        [-.19,-.08,.08,.19],[1.4,1.71,1.87,height],[-.15,.15],lambda i,j,k:i!=1 or j!=1)
    yield 'pin',block(-.08,.08,1.71,1.87,-.63,.63)
    for x in (-1,1):
        yield 'journal',block(x-.18,x+.18,1.16,1.5,-.22,.22)
        yield 'axle',rod((x,1.2,-.49),(x,1.2,.49),.09)
        for z in (-.34,.34):
            yield 'wheel',rod((x,1.2,z-.07),(x,1.2,z+.07),.3)
    yield 'cleat',block(.44,.72,1.65,1.94,.5,.83)


def scene(n, travel=0):
    """One endless line. The near run hauls the right wing out as the far run goes left."""
    if not 0<=travel<=6:
        raise ValueError('outside stage slots')
    for side in (-1,1):
        x = 21*side
        yield 'spindle',rod((x,0,0),(x,3.74,0),.14)
        yield 'sheave',rod((x,1.61,0),(x,1.97,0),.765)
        yield 'line',rod((-21,1.79,.8*side),(21,1.79,.8*side),.035)
        def point(i):
            return (x+.8*side*sin(i*pi/24),1.79,.8*cos(i*pi/24))
        for i in range(24):
            yield 'line',rod(point(i),point(i+1),.035)
        h = 20-n
        p = side*(11-.72*n+travel)
        yield from place(chariot(h),p,-1.6*side,int(side<0)*2)
        for d in (-.34,.34):
            z = -1.6*side+d
            yield 'rail',block(-20,20,.55,.9,z-.1,z+.1)
            for j in range(-20,21,4):
                yield 'foot',block(j-.2,j+.2,0,.55,z-.12,z+.12)
        # Shrinking painted colonnades, their inner edges on two converging lines.
        z = -1.6*side
        w = (h-4)*.26
        for i in range(20):
            a = p+w*(i/10-1)
            yield ('gold' if i%5==0 else 'jade'),block(a,a+w/10,4.1,h,z+.15,z+.27)
        for i in range(-2,3):
            a = p+i*w*.44
            yield 'ivory',rod((a,4.2,z-.35),(a,h-.48,z-.35),.19)
            for y in (4.1,h-.48):
                yield 'gold',block(a-.32,a+.32,y,y+.36,z-.59,z+.15)
        yield 'crown',block(p-w,p+w,h,h+.4,z-.55,z+.27)
        for a in (p-w,p+w):
            yield 'gold',rod((a,h+.4,z),(p,h+.4+w*.48,z),.15)
        yield 'board',block(-24,24,3.74,4,z-.86,z-.21)
        yield 'board',block(-24,24,3.74,4,z+.21,z+.86)
        yield 'joist',block(-24,24,3.28,3.74,z-.83,z-.41)
    yield 'board',block(-24,24,3.74,4,-.74,.74)


def spire():
    profile = [(0,6),(24,6),(25,7),(29,4),(33,4),(34,5),(37,6),(40,5),(43,1),(49,.28)]
    for i in range(32):
        def facet(r,s,y,t):
            m = block(-1,1,y,t,r-.21,r)
            x,b,z = m.vertices.T
            z += (s-r)*(b-y)/(t-y)
            x *= z*tan(pi/32)
            return m.apply_transform(rotation_matrix(i*pi/16,[0,1,0]))
        for j,((y,r),(t,s)) in enumerate(zip(profile,profile[1:])):
            if j in (0,3):
                if j==0 or i%2==0:
                    yield 'ivory' if i%2 else 'post',facet(r,s,y,t)
            else:
                for k in range(8):
                    yield 'gold' if k==0 else 'copper',facet(r+(s-r)*k/8,r+(s-r)*(k+1)/8,
                                                           y+(t-y)*k/8,y+(t-y)*(k+1)/8)
    yield 'gold',rod((0,48,0),(0,50,0),.32)


def members(travel=0):
    yield 'ishi',block(-31,31,-1,0,-56,57)
    for n in range(10):
        yield from place(scene(n,travel),0,2.46+4.92*n)
    for i in range(96):
        z = -46.8+i*.48
        yield 'board',block(-24,24,3.74,4,z,z+.48)
    yield 'board',block(-24,24,3.74,4,-.72,0)
    for j in range(26):
        z = -42+j*1.46
        for x in (-10,0,10):
            for i in range(12):
                a = x+(i-6)*.68
                yield 'velvet',block(a,a+.64,4,4.5,z,z+.56)
                yield 'velvet',block(a,a+.64,4.5,5.08,z,z+.12)
    for side in (-1,1):
        for z in (-47,49.2):
            yield from place(spire(),24*side,z)
        for j in range(25):
            z = -47+j*4
            x = side*24
            yield 'post',block(x-.35,x+.35,0,24,z-.35,z+.35)
            if j<24:
                for k in range(4):
                    y = 6*k
                    yield 'ivory',block(x-.15,x+.15,y,y+6,z+.35,z+3.65)
                    for i in range(9):
                        a = z+.65+i*.34
                        yield 'glass',block(x-.2,x+.2,y+1,y+4.8,a,a+.29)
                    yield 'gold',block(x-.48,x+.48,y+5,y+5.38,z,z+4)
        for k in range(3):
            y = 9+5*k
            a,b = sorted((15*side,24*side))
            yield 'balcony',block(a,b,y-.5,y,-47,0)
            for i in range(188):
                z = -47+i*.25
                yield 'gold',rod((15*side,y,z),(15*side,y+1.2,z),.067)
            yield 'velvet',block(15*side-.16,15*side+.16,y+1.2,y+1.42,-47,0)
        for i in range(56):
            def roof(k):
                return (26-k*.25,24+k*.37) if k<=20 else (21*(56-k)/36,31.4+(k-20)*.18)
            a,y = roof(i)
            b,t = roof(i+1)
            for j in range(200):
                z = -49+j*.5
                m = block(b,a,y,y+.16,z,z+.5)
                m.vertices[:,1] += (a-m.vertices[:,0])*(t-y)/(a-b)
                yield 'gold' if i in (0,20,55) or j%8==0 else 'copper',m.apply_transform(rotation_matrix(pi*int(side<0),[0,1,0],[0,0,1]))
        for j in range(25):
            z = -47+j*4
            yield 'truss',rod((24*side,24,z),(21*side,31.4,z),.32)
            yield 'truss',rod((21*side,31.4,z),(0,37.88,z),.32)
            yield 'tie',block(min(0,24*side),max(0,24*side),23.4,24,z-.28,z+.28)
        for i in range(11):
            z = -44+4*i
            yield 'post',rod((15*side,4,z),(15*side,23.4,z),.25)
        for i in range(4):
            x = side*(12+i*1.2)
            yield 'post',rod((x,4,-.4),(x,23.4,-.4),.54)
    for z in (-47,49.2):
        for i in range(-48,48):
            x = i*.5
            h = 37.88-min(21,abs(x))*.30857-max(0,abs(x)-21)*2.47
            yield 'ivory',block(x,x+.5,0 if z>0 or abs(x)>5 else 9,h,z-.14,z+.14)
            if i%6==0:
                yield 'post',block(x,x+.4,0,h,z-.42,z+.42)
            if z<0 and i%6 in (2,3,4):
                for k in range(3):
                    y = 10+5*k
                    yield 'glass',block(x,x+.46,y,y+3.5,z-.21,z-.14)
        for y in (9,14,19,24,30):
            yield 'gold',block(-21,21,y,y+.4,z-.58,z+.58)
    for i in range(24):
        yield 'tread',block(-6,6,0,4-i/6,-47.5-i*.34,-47.16-i*.34)
