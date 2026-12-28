"""Yoshinogari-inspired hill enclosure. Speculative joinery; metres, Y up."""
from .garan import place, slope
from .kigumi import block
from .stave import _pierced, _round_stock


def head():
    """Half of the landing. Rising tusk driven towards the rear."""
    yield 'landing',_pierced([(0,-.1),(2.6,-.1),(2.6,.6),(0,.6)],
                             [(.52,.12),(.78,.12),(.78,.38),(.52,.38)],-.4,.4).apply_transform(
                                 [[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]])
    tongue = _pierced([(.52,0),(.78,0),(.78,.7),(.52,.7)],
                      [(.555,.4),(.745,.4),(.745,.54),(.555,.54)],.12,.26)
    key = block(.555,.745,.4,.54,-.07,.57)
    for role,m in [('tenon',tongue),('kusabi',key)]:
        v = m.vertices
        bevel = v[:,1]==.54
        v[bevel,1] -= .1*v[bevel,2]
        yield role,m


def ladder(h):
    for side in (-1,1):
        for role,m in head():
            yield role,m.apply_scale([side,1,1]).apply_translation([0,h,-4])
        x = .65*side
        stile = block(x-.19,x+.19,0,h,-4,-3.5)
        stile.vertices[:,2] += .5*(stile.vertices[:,1]-h)
        yield 'split',stile
    for j in range(1,round(h/.3)+1):
        y = .3*j
        step = block(-.46,.46,y-.1,y,-4.12,-3.62)
        step.vertices[:,2] += .5*(step.vertices[:,1]-h)
        yield 'tread',step


def house(tower=False):
    h = 9 if tower else 3
    yield from ladder(h)
    floor = h+.4
    for x in (-2.35,2.35):
        for z in (-3.65,0,3.65):
            yield 'pile',_round_stock([x,0,z],[x,h,z],.22)
            if not tower:
                yield 'guard',block(x-.61,x+.61,h-.58,h-.46,z-.61,z+.61)
        yield 'bearer',block(x-.2,x+.2,h,h+.24,-3.4,4)
        if tower:
            for y in (0,3,6):
                yield 'tie',block(x-.24,x+.24,y+2.55,y+2.85,-4,4)
                for s in (-1,1):
                    yield 'brace',_round_stock([x,y,0],[x,y+2.55,s*3.65],.13)
    for i in range(37):
        z = -3.4+i*.2
        yield 'board',block(-3.5,3.5,h+.24,floor,z,z+.2)
    e = floor+3.2
    for s in (-1,1):
        for x in (-3,0,3):
            if x or s>0:
                yield 'post',block(x-.14,x+.14,floor,e,3*s-.14,3*s+.14)
        yield 'plate',block(-4,4,e,e+.24,3*s-.15,3*s+.15)
        for j in range(-15,15):
            a = j*.2
            for end in (True,False):
                if (end and s<0 and abs(a+.1)<1) or (not end and not tower and abs(a+.1)<.2):
                    continue
                if tower and j%2:
                    continue
                b = a+(.1 if tower else .2)
                lo,hi = 3*s-.08,3*s+.08
                yield 'pale' if tower else 'wall',block(*( (a,b,floor,floor+(1 if tower else 3.2),lo,hi)
                    if end else (lo,hi,floor,floor+(1 if tower else 3.2),a,b)))
        if tower:
            for a,b in ([(-3,-1),(1,3)] if s<0 else [(-3,3)]):
                yield 'rail',block(a,b,floor+.95,floor+1.1,3*s-.1,3*s+.1)
            yield 'rail',block(3*s-.1,3*s+.1,floor+.95,floor+1.1,-3,3)
        def pitch(x,z):
            return e+3.24-abs(z)
        for j in range(-10,11):
            x = .4*j
            yield slope('rafter',x-.075,x+.075,min(0,4*s),max(0,4*s),pitch,.17)
        for i in range(-22,22):
            for j in range(20):
                z = (j if s>0 else -1-j)*.2
                yield slope(('reed','honey','straw')[(i*i+j//4)%3],i*.2,(i+1)*.2,z,z+.2,
                            lambda x,z:pitch(x,z)+.17,.36)
        for x in (-4.2,4.2):
            yield 'horn',_round_stock([x,e-.76,4*s],[x,e+4.6,-1.36*s],.12)
    for x in (-3,3):
        yield 'king',block(x-.13,x+.13,floor,e+3,-.13,.13)
    yield 'ridge',block(-4.6,4.6,e+3,e+3.24,-.15,.15)
    yield 'cap',block(-4.4,4.4,e+3.77,e+3.9,-.2,.2)
    for i in range(-5,6):
        yield 'billet',_round_stock([i*.77,e+4.03,-.8],[i*.77,e+4.03,.8],.13)


def fence():
    for j in range(-140,140):
        x = (j+.5)*.25
        if abs(x)<2:
            continue
        h = 3.1+.05*(j%4)
        yield 'stake',block(x-.11,x+.11,0,h,-.11,.11)
        point = block(x-.11,x+.11,h,h+.42,-.11,.11)
        v = point.vertices
        mask = v[:,1]>h+.2
        v[mask,0] = x+(v[mask,0]-x)*.05
        v[mask,2] *= .05
        yield 'tip',point
    for a,b in [(-35,-2),(2,35)]:
        for y in (.8,2.5):
            yield 'rail',block(a,b,y,y+.15,.11,.28)
    for x in (-2,2):
        yield 'gate',block(x-.2,x+.2,0,3.68,-.2,.2)
    yield 'lintel',block(-3,3,3.68,4,-.31,.31)


def members():
    for i in range(6):
        w = 41-i
        yield 'grass',block(-w,w,i-6,i-5,-w,w)
    for t,(x,z) in enumerate(((0,-35),(35,0),(0,35),(-35,0))):
        yield from place(fence(),x,z,t)
    for x in (-26,26):
        for z in (-25,25):
            yield from place(house(True),x,z)
        for z in (-11,1,13):
            yield from place(house(),x,z,1 if x<0 else 3)
    for x in (-13,0,13):
        for z in (-24,24):
            yield from place(house(),x,z,2 if z<0 else 0)
    yield from place(house(True),0,0,scale=2)
