"""Echigo snow shrine study. Three rising worship floors, Y up, metres."""
import numpy as np
from .kigumi import block
from .garan import slope
from .woolhall import cut_stock
from .sumiyoshi import fork


def comb():
    """One metre of snow fence. A pair of folding wedges clamps the tooth down."""
    xs = [-.32,-.14,.14,.32]
    zs = [-.5,-.18,-.09,.09,.18,.5]
    yield 'rail',cut_stock(xs,[0,.36],zs,lambda i,j,k: i!=1 or k in (0,4))
    yield 'tooth',cut_stock([-.24,-.14,.14,.24],[-.34,-.2,0,.36,1.7],zs[1:-1],
                            lambda i,j,k: j==3 or i==1 and not (j==1 and k==1))
    for side in (-1,1):
        key = cut_stock([-.51,*xs,.51],[-.2,0],[-.09,.09],lambda *p: True)
        x,y,z = key.vertices.T
        face = y==(-.2 if side==1 else 0)
        y[face] = -.1+.13*x[face]
        yield 'kusabi',key


def scissors(m):
    """Cut the crossing in oblique coordinates, then scribe ends to heel and roof."""
    for s in (-1,1):
        arm = cut_stock([-9,-.32/(2*m),.32/(2*m),3],[-.32,.32],[-.25,0,.25],
                        lambda i,j,k: i!=1 or k==(s>0))
        u,v,_ = arm.vertices.copy().T
        x = u-s*v/(2*m)
        x[u==-9 if s==1 else u==3] = -9*s
        end = u==3 if s==1 else u==-9
        x[end] = s*(10*m-v[end])/(3*m)
        arm.vertices[:,0] = x
        arm.vertices[:,1] = 10+m*(10+s*x)+v
        yield 'scissor',arm


def hall(level):
    m = .55+.15*level
    def roof(x,z):
        return 10+2*m*(10-abs(x))
    for z in range(-10,11,4):
        for x in (-9,9):
            yield 'ishi',block(x-.8,x+.8,0,.55,z-.8,z+.8)
            yield 'hashira',block(x-.48,x+.48,.55,9.3,z-.48,z+.48)
            for h in (.55,8.8):
                yield 'gold',block(x-.52,x+.52,h,h+.21,z-.52,z+.52)
            a,b = sorted((x,x*9.2/9))
            yield "heel",block(a,b,10,10+m+.32,z-.3,z+.3)
        yield 'tie',block(-10,10,9.3,10,z-.36,z+.36)
        for role,mesh in scissors(m):
            yield role,mesh.apply_translation([0,0,z])
        for a in (-12,0):
            yield slope('principal',a,a+12,z-.34,z+.34,roof,.55)
    for x in range(-11,12,2):
        yield slope('purlin',x-.16,x+.16,-13,13,lambda x,z: roof(x,z)+.55,.32)
    for a in (-12,0):
        for j in range(-52,52):
            z = j/4
            if j%2==0:
                yield slope('taruki',a,a+12,z,z+.2,lambda x,z: roof(x,z)+.87,.23)
            for i in range(24):
                x = a+i/2
                yield slope(('snow','ice','snow','frost')[j%4],x,x+.5,z,z+.25,
                            lambda x,z: roof(x,z)+1.1,.22)
    for x in (-8,-5,5,8):
        y = roof(x,0)+2.34
        for j in range(-13,13):
            for role,mesh in comb():
                yield role,mesh.apply_translation([x,y,j+.5])
            foot = block(x-.23,x+.23,0,1,j-.08,j+.08)
            v = foot.vertices
            v[:,1] = np.where(v[:,1],y,roof(v[:,0],0)+1.32)
            yield 'foot',foot
    peak = roof(0,0)+1.32
    yield 'ridge',block(-.35,.35,peak,peak+.7,-13,13)
    for j in range(-10,11,2):
        yield 'katsuogi',block(-1.8,1.8,peak+.7,peak+1.2,j-.24,j+.24)
    for s in (-1,1):
        for role,mesh in fork(s*12.5):
            yield role,mesh.apply_translation([0,peak-12,0])
        for j in range(-5,6):
            x = 1.5*j
            h = roof(abs(x)+.14,0)
            yield 'gablebar',block(x-.14,x+.14,10,h,s*10-.12,s*10+.12)
        for j in range(5):
            z = -8+j*4
            x = s*9
            yield 'paper',block(x-.05,x+.05,.55,9.3,z-1.52,z+1.52)
            for k in range(15):
                a = z-1.4+.2*k
                yield 'renji',block(x-.12,x+.12,.55,9.3,a-.03,a+.03)
            for k in range(10):
                yield 'nuki',block(x-.17,x+.17,1+k*.84,1.09+k*.84,z-1.52,z+1.52)
        for j in range(5):
            yield 'altar',block(s*5-2+j*.2,s*5+2-j*.2,.55+j*.25,.8+j*.25,6,9)
    yield 'plinth',block(-10,10,0,.4,-12,12)
    for j in range(-40,40):
        yield 'board',block(j/4,(j+1)/4,.4,.55,-12,12)


def members():
    for level in range(3):
        h,z = level*4,level*30
        yield 'bank',block(-14,14,-1,h,-12+z,12+z)
        for role,mesh in hall(level):
            yield role,mesh.apply_translation([0,h,z])
        for j in range(20):
            a = z-18+j*.3
            y = h-3.45+j*.2
            yield 'riser',block(-4,4,-4,y,a,a+.3)
            yield 'tread',block(-4,4,y,y+.2,a,a+.3)
            for x in (-3.8,3.8):
                yield 'pale',block(x-.08,x+.08,y+.2,y+1.2,a+.07,a+.23)
                yield 'handrail',block(x-.12,x+.12,y+1.2,y+1.4,a,a+.3)
