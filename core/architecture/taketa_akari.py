"""Taketa bamboo light festival study. Twelve-sided hinoki lanterns, metres Y up."""
from math import pi, tan, cos, sin
from .kigumi import block
from .woolhall import cut_stock


PITCH = 7
T = tan(pi/12)


def sector(a,b,y,h,left=-1,right=1,rise=0):
    m = block(a,b,y,y+h,left,right)
    v = m.vertices
    v[:,2] *= T*v[:,0]
    v[:,1] += rise*(v[:,0]-a)/(b-a)
    return m


def joint():
    """Split at the spoke centreline. The tusk's plumb face bears on both rims."""
    for top in (False,True):
        ys = [.6,.85,1.2] if top else [0,.35,.6]
        rim = cut_stock([5.6,6.4],ys,[-2,-.24,.24,2],lambda i,j,k: k!=1 or j==int(top))
        v = rim.vertices
        edge = abs(v[:,2])==2
        v[edge,2] *= T*v[edge,0]/2
        yield 'upper' if top else 'lower',rim
    spoke = cut_stock([2,5.6,6.4,6.66,7.1],[.2,.35,.85,1],[-.42,-.24,-.11,.11,.24,.42],
                      lambda i,j,k: i==0 or (j==1 and 1<=k<=3 and not (i==2 and k==2)))
    v = spoke.vertices
    taper = v[:,0]==6.66
    v[taper,0] += .2*(v[taper,1]-.6)
    yield 'spoke',spoke
    key = block(6.4,6.66,.04,1.16,-.11,.11)
    v = key.vertices
    taper = v[:,0]>6.4
    v[taper,0] += .2*(v[taper,1]-.6)
    yield 'tusk',key


def bay(level,last):
    yield from joint()
    yield 'curb',sector(1.6,2,.2,.8)
    for s in (-1,1):
        z = s*1.06
        yield 'hashira',block(5.7,6.3,1.2,7,z-.24,z+.24)
        yield 'renji',block(6.48,6.65,1.2,5.4,s*1.59-.07,s*1.59+.07)
    yield 'amber' if level%2 else 'washi',sector(6.31,6.36,1.2,4.2)
    # A diamond of open slots in each woven screen, reversed on alternate floors.
    for j in range(9):
        for k in range(-4,5):
            if abs(k)+abs(j-4) in ((1,3) if level%2 else (2,4)):
                continue
            yield 'take' if j%2 else 'bamboo',block(6.36,6.48,1.2+.46*j,1.65+.46*j,.34*k-.165,.34*k+.165)
    yield 'nuki',sector(6.3,6.9,5.4,.28)
    for k in range(-3,4):
        yield 'taruki',sector(6.35,9,5.68,.16,(k-.22)/3.5,(k+.22)/3.5,-1.325)
    for i in range(6):
        for j in range(8):
            yield 'kawara',sector(6.35+i*.46,6.81+i*.46,5.84-i*.23,.13,j/4-1,j/4-.75,-.23)
    yield 'fascia',sector(9,9.14,4.17,.23)
    if last:
        yield 'cap',sector(5.5,6.35,7,.32)
        for i in range(10):
            for j in range(6):
                yield 'hood',sector(.3+.61*i,.91+.61*i,15-.768*i,.18,j/3-1,(j+1)/3-1,-.768)
        yield 'ridge',sector(.3,6.4,15.18,.2,-1,-.94,-7.68)


def turn(m,i):
    c,s = cos(i*pi/6),sin(i*pi/6)
    v = m.vertices
    v[:,[0,2]] = v[:,[0,2]] @ [[c,s],[-s,c]]
    return m


def tower(n):
    for level in range(n):
        stock = list(bay(level,level==n-1))
        for i in range(12):
            for role,m in stock:
                yield role,turn(m.copy(),i).apply_translation([0,PITCH*level,0])
    y = n*PITCH
    yield 'shinbashira',block(-.3,.3,y,y+12,-.3,.3)
    for i in range(9):
        r = .93-.067*i
        yield 'shachi',block(-r,r,y+8.2+i*.38,y+8.34+i*.38,-r,r)


def members():
    yield 'ishi',block(-35,35,-1,0,-35,35)
    for x in (-24,0,24):
        for z in (-24,0,24):
            for role,m in tower(7-(abs(x)+abs(z))//12):
                yield role,m.apply_translation([x,0,z])
