"""Nijō-inspired staggered audience palace. Metres Y-up, entry at -Z.

The uguisubari clips model metal contact, not an acoustic simulation.
"""
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent
from .phoenix import passage


def floor():
    for x in range(-11,12,2):
        for z in range(-7,8,2):
            yield 'shoe', block(x-.3,x+.3,0,.26,z-.3,z+.3)
        yield 'bearer', block(x-.16,x+.16,.26,.52,-8,8)
    for j in range(16):
        z = j-7.5
        yield 'sleeper', block(-12,12,.52,.78,z-.1,z+.1)
    for i in range(96):
        x = i*.25-12
        for a,b in ((-8,-4),(-4,4),(4,8)):
            yield 'board', block(x,x+.25,.78,.9,a,b)
        # Two cheeks of a folded iron staple rub against a descending square nail.
        for z in (-7.5,6.5):
            yield 'clip', block(x+.07,x+.18,.62,.75,z+.1,z+.12)
            for u in (.07,.135):
                yield 'lip', block(x+u,x+u+.045,.62,.645,z+.12,z+.21)
            yield 'nail', block(x+.115,x+.135,.58,.78,z+.15,z+.17)
    for j in range(8):
        for i in range(10):
            x,z = 2*i-10,j-4
            yield 'tatami', block(x,x+2,.9,.96,z,z+.96)
            yield 'heri', block(x,x+2,.9,.96,z+.96,z+1)


def panel():
    yield 'leaf', block(0,1,.96,3.36,-.02,.02)
    for u in (0,.96):
        yield 'stile', block(u,u+.04,.96,3.36,-.035,-.02)
    # Gilt ground and pine in low relief, all within the bypass clearance.
    trunk = block(.33,.415,1,2.73,-.032,-.02)
    trunk.vertices[:,0] += .14*(trunk.vertices[:,1]-1)
    yield 'bark', trunk
    for i,(u,v) in enumerate(((.1,.68),(.36,.92),(.24,.8),(.43,.75))):
        y = 1.65+i*.34
        yield 'pine', block(u,v,y,y+.11,-.04,-.032)
        yield 'needle', block(u+.08,v-.08,y+.11,y+.18,-.04,-.032)
    yield 'pull', block(.84,.93,1.84,1.97,-.045,-.02)


def partition(length, opening=0):
    """Central pair slide behind the flanking leaves, with 80 mm track pitch."""
    if not 0 <= opening <= 1:
        raise ValueError('travel outside track')
    yield 'kamoi', block(-length,length,3.36,3.58,-.11,.11)
    for i in range(-length,length):
        moving = i in (-1,0)
        shift = (1 if i==0 else -1)*opening if moving else 0
        yield from place(panel(),i+shift,.04 if moving else -.04)
    for i in range(-length*4,length*4):
        yield 'ranma', block(i/4,i/4+.05,3.58,5.4,-.04,.04)


def hall(opening, rise):
    yield from floor()
    for sign in (-1,1):
        yield from place(partition(10,opening),0,4*sign)
        yield from place(partition(4),10.12*sign,0,1)
        yield 'keta', block(-11,11,6.94,7.15,6.2*sign-.23,6.2*sign+.23)
    for x in range(-10,11,4):
        yield from place(wedged_bent(6,0,.9,6.3),x,0,1)
        for sign in (-1,1):
            yield from tokyo(x,6.3,6*sign,sign)
        yield 'strut', block(x-.12,x+.12,5.91,7.3,-.12,.12)
    yield 'spine', block(-10.2,10.2,7.3,7.6,-.14,.14)
    for x in (-4,0,4):
        yield 'king', block(x-.14,x+.14,7.6,5.82+rise,-.14,.14)
    yield 'ridgebeam', block(-4.3,4.3,5.82+rise,6.2+rise,-.15,.15)
    for i in range(-10,11):
        yield 'coffer', block(i-.06,i+.06,5.4,5.54,-6,6)
    for j in range(-6,7):
        yield 'rail', block(-10.06,10.06,5.54,5.65,j-.05,j+.05)
    for role,m in sori(14,10,9,rise,6.2,10):
        # Pack each long-face rafter down to the level plate. Copy the actual
        # soffit vertices so even the outer lifted fans get a full-width seat.
        if role=='taruki':
            v = m.vertices
            if abs(abs(v[0,2])-6.4)<1e-6 and abs(abs(v[1,2])-5.5)<1e-6 and abs(v[0,0])<10.9:
                pad = m.copy()
                w = pad.vertices
                w[1::2] = v[::2]*.6+v[1::2]*.4
                w[[2,3,6,7]] = w[[0,1,4,5]]
                w[[0,1,4,5],1] = 7.15
                yield 'packing', pad
        yield role,m
    yield 'cap', block(-5,5,6.2+rise,6.36+rise,-1,1)
    yield 'ridge', block(-5,5,6.36+rise,6.86+rise,-.21,.21)


def members(opening=1):
    for i in range(3):
        yield from place(hall(opening,4.8+.6*i),12*i,28*i)
        if i<2:
            yield from place(passage(12,upper=False),12*i+6,28*i+8,1)
    for i in range(6):
        yield 'tread', block(-2,2,0,.15*(i+1),-10.1+.35*i,-9.75+.35*i)
