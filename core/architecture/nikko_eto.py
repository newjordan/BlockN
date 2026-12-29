"""Nikkō Eto — speculative procession through the twelve earthly branches. Y up."""
import numpy as np
import trimesh
from .garan import gallery, place
from .kigumi import block
from .woolhall import cut_stock
from .yomeimon import gate, chrysanthemum, kondo

# Seven-column gold tesserae: 子丑寅卯辰巳午未申酉戌亥, read from the approach.
SIGNS = (
    (62,4,8,127,8,8,24), (62,18,18,126,34,34,127),
    (8,127,73,62,42,62,34), (34,94,82,82,86,112,48),
    (63,32,62,32,63,42,53), (126,2,126,64,64,65,63),
    (32,63,72,8,127,8,8), (8,62,8,127,28,42,73),
    (8,127,73,127,73,127,8), (127,20,127,85,99,65,127),
    (5,63,36,60,37,34,77), (8,127,16,36,26,12,99))
GATES = (-32,0,32)


def roundwood(a,b,r,bore=None):
    if bore is None:
        m = trimesh.creation.cylinder(radius=r,height=b-a,sections=48)
    else:
        m = trimesh.creation.annulus(r_min=bore,r_max=r,height=b-a,sections=48)
    m.vertices[:] = m.vertices[:,[1,2,0]]+[0,(a+b)/2,0]
    return m


def collar(r=.16):
    """Two removable semicircular jaws, turned with a rebate for a bronze band."""
    for side in (0,1):
        m = cut_stock([r+.004,.30,.36],[0,.15,.33,.48],np.arange(25),
                      lambda i,j,k: not (i==j==1))
        rho,y,k = m.vertices.copy().T
        a = (k+24*side)*np.pi/24
        m.vertices[:] = np.column_stack((rho*np.cos(a),y,rho*np.sin(a)))
        yield ('jaw','cheekwood')[side],m
    yield 'band',roundwood(.15,.33,.38,.30)


def panel(sign,r=.16):
    yield 'shaft',roundwood(.04,.54,r)
    yield 'shaft',roundwood(5.08,5.58,r)
    yield 'thrust',roundwood(.48,.54,.29,r)
    yield 'thrust',roundwood(5.08,5.14,.29,r)
    yield 'field',block(-1.51,1.51,.54,5.08,-.13,.13)
    for s in (-1,1):
        yield 'stile',block(1.62*s-.11,1.62*s+.11,.54,5.08,-.17,.17)
    for h in (.68,4.94):
        yield 'gold',block(-1.51,1.51,h-.06,h+.06,-.21,-.13)
    for j,row in enumerate(SIGNS[sign]):
        for i in range(7):
            if row & (64>>i):
                x,y = .37*(i-3),2.81+.43*(3-j)
                yield 'glyph',block(x-.18,x+.18,y-.21,y+.21,-.23,-.13)
    yield from place(chrysanthemum(0,2.81/2.35,-.13/2.35),0,0,2,2.35)


def groups():
    for i in range(12):
        yield (GATES[i%6//2]+(-5 if i%2==0 else 5),0,-5 if i<6 else 5),place(panel(i),0,0,2*(i//6))


def members():
    yield 'court',block(-49,49,-4.8,0,-11,46)
    for c in GATES:
        yield from place(gate(open_lower=True),c,0)
        yield from place(kondo.members(),c,27,scale=.71)
        for j in range(24):
            z = -11-.4*j
            yield 'approach',block(c-8,c+8,-4.8,-.2*j,z-.4,z)
            for s in (-1,1):
                yield 'cheek',block(c+s*8.3-.3,c+s*8.3+.3,-4.8,.45-.2*j,z-.4,z)
    for x in (-22,10):
        yield from place(gallery(0,12),x,0)
    for (x,_,z),_ in groups():
        for h in (0,5.14):
            for role,m in collar():
                yield role,m.apply_translation([x,h,z])
    for pivot,stock in groups():
        for role,m in stock:
            yield role,m.apply_translation(pivot)
