"""Taktsang-inspired ascent: five prayer houses hung off a fractured cliff."""
from math import pi
from trimesh.transformations import rotation_matrix
from .dzong import tower
from .kigumi import block
from .woolhall import cut_stock


def stack():
    """Four projecting baulks. Opposed tapered swords trap the wall between them."""
    for i,role in enumerate(('root','step','arm','reach')):
        m = cut_stock([-.27,-.09,.09,.27],[-2+.45*i,-2+.45*(i+1)],
                      [-2.3-i,-.88,-.6,.6,.88,3.6],
                      lambda a,b,c: not (a==1 and c in (1,3)))
        x,y,z = m.vertices.T
        outer = abs(abs(z)-.88)<1e-6
        z[outer] *= 1+.06*y[outer]
        tip = z<-1
        z[tip] += .7*(-2+.45*(i+1)-y[tip])
        yield role,m
    for s in (-1,1):
        m = block(-.09,.09,-2.22,-.2,.6,.88)
        x,y,z = m.vertices.T
        z[z>.7] *= 1+.06*y[z>.7]
        if s<0:
            m.apply_transform([[-1,0,0,0],[0,1,0,0],[0,0,-1,0],[0,0,0,1]])
        yield 'sword',m


def gallery():
    for x in range(-8,9,2):
        for role,m in stack():
            yield role,m.apply_translation([x,0,0])
        if x<8:
            yield 'plaster',block(x+.27,x+1.73,-2,-.2,-.6,.6)
        yield 'vermilion',block(x-.1,x+.1,0,1.3,-5.1,-4.9)
        yield 'gold',block(x-.15,x+.15,1.3,1.43,-5.15,-4.85)
        if x<8:
            for j in range(1,10):
                u = x+j*.2
                yield 'jade',block(u-.035,u+.035,.18,1.08,-5.05,-4.95)
            for v in (.06,1.08):
                yield 'rail',block(x+.1,x+1.9,v,v+.12,-5.09,-4.91)
    for i in range(26):
        z = -5.2+i*.2
        yield 'board',block(-8.3,8.3,-.2,0,z,z+.2)
    # Split the foundation around the sockets, leaving both blade ends exposed below.
    for x in range(-8,8,2):
        yield 'ishi',block(x+.27,x+1.73,-2,-.2,.6,3.6)
    yield 'ishi',block(-8.27,8.27,-2,-.2,3.6,12.6)
    yield 'sill',block(-8.27,8.27,-.2,0,0,12.6)


def flight():
    for j in range(40):
        x,y,z = 8.3+.235*j,.2*j,-3+.125*j
        yield 'tread',block(x,x+.235,y,y+.2,z-1,z+1)
        for s in (-1,1):
            u = z+s*.91
            seat = block(0,.235,-.22,0,-.09,.09)
            a,b,c = seat.vertices.T
            b[(a>0)&(b<0)] += .2
            c += a*5/9.4
            yield 'seat',seat.apply_translation([x,y,u])
            yield 'railpost',block(x+.07,x+.16,y+.2,y+1.24,u-.045,u+.045)
    for s in (-1,1):
        for role,h,t in [('stringer',-.72,.5),('rail',1.14,.13)]:
            m = block(0,9.4,h,h+t,-.09,.09)
            x,y,z = m.vertices.T
            y += 8*x/9.4
            z += 5*x/9.4+s*.91
            yield role,m.apply_translation([8.3,0,-3])


def shrine():
    yield 'vermilion',block(-6,6,.15,.86,8.7,10.9)
    yield 'gold',block(-6.1,6.1,.86,.98,8.6,11)
    for i in range(-6,7):
        x = i*.88
        yield 'post',block(x-.06,x+.06,.98,2.8,9.54,9.66)
        for j in range(16):
            m = block(-.07,.07,1.12,2.58,.07,.35)
            m.vertices[:,0] *= m.vertices[:,2]/.35*.99456
            m.apply_transform(rotation_matrix(j*pi/8,[0,1,0]))
            yield 'gold' if j%2 else 'copper',m.apply_translation([x,0,9.6])
        for v in (.98,2.58):
            yield 'sill',block(x-.36,x+.36,v,v+.14,9.24,9.96)
    yield 'rail',block(-6,6,2.8,3,9.2,10)


def members():
    for n in range(5):
        origin = [(n-2)*26,8*n,5*n]
        for role,m in tower(8,6,(2,3,2,4,3)[n]):
            # Replace the ground-floor central slit bays with an open portal.
            if role in ('plaster','sill') and m.bounds[1,2]<=-5.49 and m.bounds[1,1]<=5:
                if m.extents[0]>15 or abs(m.bounds[:,0].mean())<4:
                    continue
            if role!='ishi':
                yield role,m.apply_translation([origin[0],origin[1],origin[2]+6])
        for a,b in ((-8,-4),(4,8)):
            yield 'plaster',block(a,b,0,1,0,.5).apply_translation(origin)
        for a,b in ((-4,-1.5),(1.5,4)):
            yield 'plaster',block(a,b,0,5,0,.5).apply_translation(origin)
        for a,b in ((-1.5,-1.2),(1.2,1.5)):
            yield 'vermilion',block(a,b,0,3,0,.5).apply_translation(origin)
        yield 'gold',block(-1.5,1.5,3,3.28,-.2,.5).apply_translation(origin)
        yield 'plaster',block(-1.5,1.5,3.28,5,0,.5).apply_translation(origin)
        for role,m in shrine():
            yield role,m.apply_translation(origin)
        for role,m in gallery():
            yield role,m.apply_translation(origin)
        if n<4:
            for role,m in flight():
                yield role,m.apply_translation(origin)
        for i in range(13):
            x = origin[0]+2*i-13
            z = origin[2]
            for k in range(9+4*n):
                y = -20+2*k
                front = 1.2+((7*i+3*k)%11)*.19 if 2<=i<=10 else 7+i%3
                yield 'ishi',block(x,x+2,y,y+2,z+front,z+17)
            yield 'crag',block(x,x+2,-20,12+8*n+(i*7)%13,z+17,z+24)
