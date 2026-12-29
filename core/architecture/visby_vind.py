"""Visby-inspired Baltic guild waterfront; speculative oak windlasses, Y up."""
from math import pi, cos, sin
from .woolhall import block, brace, cut_stock
from .chichibu import roundwood


def scarf(offset=0):
    """Opposed half-depth tongues pierced by two radial tapered trenails."""
    z = [-.7,-.43,-.33,.33,.43,.7]
    for i,role in enumerate(('heel','toe')):
        ends = [-2-offset,*z] if not i else [*z,2-offset]
        m = cut_stock([-.24,-.05,.05,.24],[3.84,4,4.16],ends,
                      lambda a,b,c: c==5*i or b==i and not (a==1 and c+i in (2,4)))
        x,y,t = m.vertices.T
        taper = 1+1.5*(y-4)
        x[abs(x)<.1] *= taper[abs(x)<.1]
        for s in (-1,1):
            mask = abs(t-.38*s)<.06
            t[mask] = .38*s+(t[mask]-.38*s)*taper[mask]
        yield role,m.apply_translation([0,0,offset])
    for s in (-1,1):
        m = block(-.05,.05,3.8,4.2,-.05,.05)
        m.vertices[:,::2] *= 1+1.5*(m.vertices[:,1:2]-4)
        yield 'trenail',m.apply_translation([0,0,offset+s*.38])


def roll(a):
    return [[cos(a),-sin(a),0,0],[sin(a),cos(a),0,0],[0,0,1,0],[0,0,0,1]]


def shaft(r,start,end,bore=0):
    return roundwood(r,end-start,0,0,0,bore).apply_transform([[1,0,0,0],[0,0,-1,0],[0,1,0,start],[0,0,0,1]])


def drum():
    yield 'axle',shaft(.44,-3.6,4.4)
    yield 'spool',shaft(.82,2.58,4.2,.44)
    for side in (-1,1):
        z = 2.14*side
        yield 'felloe',shaft(4.23,z-.14,z+.14,3.62)
        yield 'hub',shaft(1,z-.14,z+.14,.44)
        for j in range(12):
            yield 'spoke',block(-.13,.13,.98,3.64,z-.14,z+.14).apply_transform(roll(j*pi/6))
    for j in range(48):
        for role,m in scarf(.48*(-1)**j):
            yield role,m.apply_transform(roll(j*pi/24))
        if j%2:
            yield 'cleat',block(-.09,.09,3.68,3.84,-2,2).apply_transform(roll(j*pi/24))


def guild(n):
    e = 5*n
    for floor in range(n):
        h = floor*5
        for j in range(120):
            z = -20+j/3
            yield 'board',block(-10,10,h,h+.2,z,z+1/3)
        for z in range(-20,21,5):
            yield 'tie',block(-10,10,h+4.55,h+5,z-.23,z+.23)
            for x in (-9.6,-4,4,9.6):
                yield 'mast',block(x-.25,x+.25,h+.2,h+4.55,z-.25,z+.25)
                for s in (-1,1):
                    if abs(x+s*2)<10:
                        yield 'knee',brace(x,h+2.75,z,2*s,1.8)
        for s in (-1,1):
            for j in range(-4,4):
                z = j*5
                for k in range(15):
                    t = z+.25+.3*k
                    x = 9.6*s
                    yield 'ochre',block(x-.1,x+.1,h+.2,h+2,t,t+.298)
                    yield 'glass',block(x-.05,x+.05,h+2,h+4.55,t,t+.298)
                    yield 'mullion',block(x-.13,x+.13,h+2,h+4.55,t,t+.04)
            for j in range(-5,5):
                x = j*2
                if abs(x+1)==1:
                    continue
                z = 20*s
                yield 'red',block(x,x+2,h+.2,h+4.55,z-.15,z+.15)
                yield 'glass',block(x+.32,x+1.68,h+1.45,h+3.94,z-.18,z+.18)
                for k in range(6):
                    u = x+.32+k*.26
                    yield 'cream',block(u,u+.06,h+1.4,h+4,z-.21,z+.21)
                for y in (1.4,2.8,4):
                    yield 'cream',block(x+.23,x+1.77,h+y,h+y+.08,z-.23,z+.23)
            for k in range(21):
                yield 'rail',block(k*.2-2,k*.2-1.92,h+.2,h+1.55,20*s-.07,20*s+.07)
            yield 'gold',block(-2,2,h+1.55,h+1.69,20*s-.12,20*s+.12)
    yield 'loft',block(-10,10,e,e+.32,-20,26)
    for s in (-1,1):
        for j in range(int(s>0),6):
            x = 2*j*s
            top = e+19-3*j
            yield 'red',block(x-1,x+1,e+.32 if j>=3 else e+10,top,19.9,20.3)
            yield 'cream',block(x-1.1,x+1.1,top,top+.33,19.7,20.5)
            yield 'gold',roundwood(.24,1.2,x,top+.33,20.1)
        for j in range(40):
            x = j*.25
            yield 'gable',block(min(s*x,s*(x+.25)),max(s*x,s*(x+.25)),e+.32,e+15.4-1.5*x,-20.2,-20)
        for j in range(41):
            z = j-20
            yield 'rafter',brace(10*s,e,z,-10*s,15)
        for j in range(32):
            for k in range(80):
                m = block(-10.4+j*.325,-10.4+(j+1)*.325,0,.18,k*.5-20,k*.5-19.503)
                m.vertices[:,1] += e+15.28+1.5*m.vertices[:,0]
                if s==1:
                    m.apply_scale([-1,1,1])
                yield 'kawara',m
        yield 'cantilever',block(4*s-.24,4*s+.24,e-.45,e,15,26)
        m = block(4*s-.2,4*s+.2,e-4.8,e-.45,19.8,20.2)
        m.vertices[:,2] += (m.vertices[:,1]-e+4.8)*1.2
        yield 'shore',m
        for z in (20,26):
            yield 'porch',block(4*s-.2,4*s+.2,e+.32,e+10,z-.2,z+.2)
        m = block(-5.6,0,e+10.4,e+10.64,19.5,26.6)
        m.vertices[:,1] += (m.vertices[:,0]+5.6)*.625
        yield 'hood',m.apply_scale([s,1,1])
    for z in (20,26):
        t = 19.8 if z==20 else 25.42
        yield 'bearing',shaft(.8,t,t+.32,.45).apply_translation([0,e+5,0])
        yield 'stand',block(-.28,.28,e+.32,e+4.25,t,t+.32)
        yield 'lintel',block(-5.6,5.6,e+10,e+10.4,z-.22,z+.22)
    for role,m in drum():
        yield role,m.apply_translation([0,e+5,23])


def members():
    for i in range(-2,3):
        for role,m in guild(6-abs(i)):
            yield role,m.apply_translation([25*i,0,-3*i*i])
