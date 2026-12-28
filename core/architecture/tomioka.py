"""Meiji silk works study, metres Y up. Twenty-four clear-span production bays."""
from math import pi, sin, cos
from .kigumi import block, wedged_bent
from .suisya import shaft


def pitched(a, b, y, thickness, z, end):
    m = block(*sorted((a,b)), y, y+thickness, z, end)
    m.vertices[:,1] -= abs(m.vertices[:,0])*.5
    return m


def frame(z):
    yield from wedged_bent(8,z,.3,6)
    yield 'tie', block(-8.28,8.28,6,6.4,z-.18,z+.18)
    yield 'strainer', block(-2.84,2.84,8.54,8.82,z-.14,z+.14)
    for s in (-1,1):
        x = s*8
        yield 'ishi', block(x-.39,x+.39,0,.3,z-.39,z+.39)
        yield 'principal', pitched(0,x,10.4,.34,z-.16,z+.16)
        # Tapered heel packing under the last 280 mm of each principal.
        heel = block(*sorted((s*7.7,s*7.98)),6.4,6.55,z-.16,z+.16)
        top = heel.vertices[:,1]>6.5
        heel.vertices[top,1] = 10.4-.5*abs(heel.vertices[top,0])
        yield 'heel', heel
        q = block(s*3-.16,s*3+.16,6.4,10.4,z-.16,z+.16)
        high = q.vertices[:,1]>9
        q.vertices[high,1] -= abs(q.vertices[high,0])*.5
        yield 'queen', q
        # Raking strut: horizontal foot, mitred head against principal soffit.
        m = block(3.16,3.56,6.4,7.4,z-.13,z+.13)
        for v in m.vertices:
            if v[1]>7:
                v[0] += 2.2
                v[1] = 10.4-v[0]*.5
        if s<0:
            # Reflect about the ridge, preserving the face winding.
            m.apply_transform([[-1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
        yield 'strut', m
        for face in (-1,1):
            c = z+face*.2
            yield 'strap', block(s*3-.1,s*3+.1,6.02,6.38,c-.02,c+.02)
            yield 'strap', block(s*3-.1,s*3+.1,6.38,6.91,*sorted((z+face*.16,z+face*.22)))
        for h in (6.2,6.76):
            yield 'bolt', shaft(s*3,h,z-.25,z+.25,.045)
        yield 'drop', block(s*3-.09,s*3+.09,4.24,6,z-.08,z+.08)
        yield 'bearing', block(s*3-.16,s*3+.16,4,4.24,z-.11,z+.11)


def station(x,z):
    for d in (-.38,.38):
        yield 'leg', block(x+d-.05,x+d+.05,0,.82,z-.46,z+.46)
    yield 'board', block(x-.52,x+.52,.82,.92,z-.5,z+.5)
    yield 'basin', block(x-.42,x+.42,.92,1.1,z-.28,z+.28)
    yield 'silk', block(x-.37,x+.37,1.1,1.12,z-.24,z+.24)
    for d in (-.34,.34):
        yield 'fork', block(x-.05,x+.05,.92,1.72,z+d-.04,z+d+.04)
    yield 'spindle', shaft(x,1.65,z-.39,z+.47,.036)
    for j in range(6):
        a = j*pi/3
        u,v = x+.28*cos(a),1.65+.28*sin(a)
        yield 'silk', block(u-.025,u+.025,v-.025,v+.025,z-.29,z+.29)
        for d in (-.25,.25):
            m = block(0,.28,-.02,.02,z+d-.02,z+d+.02)
            m.apply_transform([[cos(a),-sin(a),0,x],[sin(a),cos(a),0,1.65],[0,0,1,0],[0,0,0,1]])
            yield 'spoke', m
    for y in (1.65,4.12):
        yield 'pulley', shaft(x,y,z+.39,z+.47,.15)
    for d in (-.16,.16):
        yield 'belt', block(x+d-.01,x+d+.01,1.65,4.12,z+.4,z+.46)


def members():
    yield 'floor', block(-8.4,8.4,-.24,0,-48.4,48.4)
    for z in range(-48,49,4):
        yield from frame(z)
    for s in (-1,1):
        yield 'shaft', shaft(3*s,4.12,-48.2,48.2,.065)
        for j in range(5):
            a = 2*j
            yield 'purlin', pitched(s*max(0,a-.1),s*(a+.1),10.74,.2,-49,49)
        for z in range(-49,50):
            yield 'rafter', pitched(0,s*9,10.94,.15,z-.05,z+.05)
        for z in range(-49,49):
            for j in range(18):
                yield 'kawara', pitched(s*j/2,s*(j+1)/2,11.09,.12,z,z+1)
        x = 8*s
        for z in range(-48,48,4):
            for j in range(6):
                yield 'brick', block(x-.12,x+.12,j*.2,j*.2+.195,z+.2,z+3.8)
            yield 'glass', block(x-.04,x+.04,1.2,5.35,z+.2,z+3.8)
            for j in range(9):
                c = z+.4+j*.4
                yield 'sash', block(x-.09,x+.09,1.2,5.35,c-.035,c+.035)
            for j in range(6):
                h = 1.2+j*.8
                yield 'sash', block(x-.1,x+.1,h,h+.08,z+.2,z+3.8)
            for d in (.65,2,3.35):
                yield from station(s*3,z+d)
        # Gable ends: brick piers flanking an open central wagon door.
        c = s*48
        for side in (-1,1):
            yield 'brick', block(*sorted((side*2,side*7.8)),0,5.35,c-.12,c+.12)
            yield 'sill', block(*sorted((side*.001,side*8)),6.26,6.39,*sorted((c+s*.18,c+s*.46)))
            for j in range(40):
                a = j*.2
                m = pitched(side*a,side*(a+.2),10.3,.1,c+s*.36-.10,c+s*.36+.10)
                m.vertices[m.vertices[:,1]<10.35-.5*abs(m.vertices[:,0]),1] = 6.39
                yield 'gable', m
