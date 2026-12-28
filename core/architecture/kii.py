"""Kii-inspired whale signal headland, three helical watch towers. Y up, metres."""
from math import sin, cos, pi
from .kigumi import block
from .tana import K, panel
from .woolhall import cut_stock
from .stave import _round_stock


PITCH = 5.0


def fork(length=PITCH):
    """Open post head with a transverse tapered drift through both ears and arm."""
    def bore(xs,ys,ear):
        m = cut_stock(xs,ys,[-3.4,-3.09,-2.91,-2.6],
                      lambda i,j,k: not ((ear and i==1 and j>0) or (j==len(ys)-3 and k==1)))
        x,y,z = m.vertices.T
        # Widen bore towards +X; bottom arris remains level.
        y[y==-.18] += .08*x[y==-.18]
        return m
    yield 'fork',bore([-.36,-.16,.16,.36],[-length,-.54,-.34,-.18,0],True)
    arm = bore([-.16,.16],[-.54,-.34,-.18,0],False)
    z = arm.vertices[:,2]
    z[z==-3.4],z[z==-2.6] = -6.25,-1.6
    yield 'arm',arm
    pin = block(-.52,.52,-.34,-.18,-3.09,-2.91)
    x,y,_ = pin.vertices.T
    y[y==-.18] += .08*x[y==-.18]
    yield 'drift',pin


def flight(i,h,exit_bay=False):
    """One polygon bay; half-bay steps, level at every quarter turn."""
    rise = .125 if i%6 else 0
    if not rise:
        for role,m in fork(PITCH if h>5.8 else h-1):
            yield role,m.apply_translation([0,h-.42,0])
        yield 'brace',_round_stock((0,max(.58,h-3),-3.4),(0,h-.96,-5.85),.15)
    for j in range(2):
        y = h+j*rise
        yield 'tread',panel(3.85,6.25,j-1,j,y-.12,.12)
        for r in (4,6):
            # Stringer top rises to the underside of a matching tapered packing.
            for role,base,t in [('string',-.42,.23),('pack',-.19,.07)]:
                m = panel(r-.11,r+.11,j-1,j,y+base,t)
                x,b,z = m.vertices.T
                low = b<y-.13
                b[low] += rise*(x[low]/(-K*z[low])-j)
                yield role,m
            if exit_bay and r==4:
                continue
            yield 'railpost',block(-.052,.052,y,y+1.1,-r-.052,-r+.052).apply_translation(((j-.5)*K*r,0,0))
            for level in (.52,1.1):
                m = panel(r-.076,r+.076,j-1,j,y+level,.087)
                x,b,z = m.vertices.T
                b[:] += rise*(x/(-K*z)-j+.5)
                yield 'rail',m


def canopy(h,r,n):
    def roof(d):
        return h+.075*(r-d)**2
    for j in range(n):
        a,b = [.45+(r-.45)*k/n for k in (j,j+1)]
        pitch = (roof(a)-roof(b))/(b-a)
        for u in (-.75,-.25,.25,.75):
            yield 'rafter',panel(a,b,u-.065,u+.065,roof(a),.19,pitch)
        for k in range(8):
            yield 'kawara',panel(a,b,k/4-1,(k+1)/4-1,roof(a)+.19,.105,pitch)
        yield 'cap',panel(a,b,-.045,.045,roof(a)+.295,.055,pitch)
    yield 'fascia',panel(r-.09,r,-1,1,h-.22,.22)


def bay(i,turns):
    for j in range(9):
        yield 'ishi',panel(.24+j,1.24+j,-1,1,-2.3,2.3)
    top = turns*PITCH+2
    if i%6==0:
        yield 'pad',block(-.49,.49,0,.58,-3.49,-2.51)
    if i==0:
        for j in range(10):
            yield "board",block(-4+.34*j,-3.66+.34*j,0,.19*(j+1),-5.9,-4.25)
    for j in range(turns):
        h = 2+j*PITCH+2*.125*(i-(i+5)//6)
        yield from flight(i,h,i==23 and j==turns-1)
        if i%3==0:
            yield 'post',block(-.22,.22,j*5,(j*5+5 if j+1<turns else top-.22),-1.6,-1.16)
        yield 'nuki',panel(1.6,1.84,-1,1,j*5+.45,.26)
        for k in range(6):
            yield 'screen',panel(1.85,1.91,k/3-1,k/3-.87,j*5+.71,4.74)
    # Observation deck inside the last coil, signal shutters and two swept eaves.
    yield 'board',panel(.4,3.85,-1,1,top-.22,.22)
    if i%6==0:
        length = 5-1.25*(i//6)
        yield 'post',block(-.36,.36,top-length-.42,top-.22,-3.4,-2.6)
    if i%3==0:
        yield 'post',block(-.17,.17,top,top+3.6,-3.19,-2.85)
        for j in range(4):
            yield 'nuki',block(-.19,.19,top+2.6+.25*j,top+2.85+.25*j,-3.6-.79*j,-2.7)
    if i not in (0,1,23):
        yield 'plaster',panel(3.21,3.31,-1,1,top,1)
        yield 'rail',panel(3.18,3.34,-1,1,top+1,.12)
    yield from canopy(top+3.55,7.1,16)
    yield 'plaster',panel(1.9,2,-1,1,top+5.9,1.4)
    yield from canopy(top+7.3,4.3,10)


def members():
    yield 'sea',block(-33,33,-3,-2.3,-17,18)
    for cx,cz,s,n in [(0,0,1,6),(-17,6,.78,4),(17,6,.78,4)]:
        yield 'rock',_round_stock((cx,-2.3,cz),(cx,-.1,cz),9*s)
        y = (n*5+10.75)*s
        yield 'mast',_round_stock((cx,0,cz),(cx,y+4*s,cz),.46*s)
        for j in range(7):
            r = (.94-.08*j)*s
            yield 'gold',_round_stock((cx,y+.37*j*s,cz),(cx,y+(.37*j+.19)*s,cz),r)
        for i in range(24):
            a = pi*i/12
            for role,m in bay(i,n):
                x,z = m.vertices[:,[0,2]].T
                m.vertices[:,0] = x*cos(a)-z*sin(a)
                m.vertices[:,2] = x*sin(a)+z*cos(a)
                m.vertices[:] = m.vertices*s+[cx,0,cz]
                yield role,m
