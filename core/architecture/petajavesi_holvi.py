"""Holvi — imagined Finnish log crossing on the Petäjävesi arms. Metres, Y up."""
from math import cos, sin, pi
from .petajavesi_crib import arm, turn, wedge, block
from .woolhall import cut_stock


def pendentive(depth=.16):
    """Seven corbels. Twin stopped ridges rise into the next inward course."""
    if not .08<=depth<=.24:
        raise ValueError('insufficient web or engagement')
    for j in range(7):
        x,y,w = 13-.5*j,21+.6*j,1.25+.46*j
        xs = [x+u for u in (-.65,-.41,-.09,.09,.41,.65)]
        zs = [-w,-1,-.34,.34,1,w]
        def keep(i,h,k):
            ridge = k in (1,3)
            if h==2:
                return j<6 and i==1 and ridge
            return not (j and h==0 and i==3 and ridge)
        yield 'heart' if j%2 else 'sap',cut_stock(xs,[y,y+depth,y+.6,y+.6+depth],zs,keep)


def dome():
    yield 'spring',wedge(9.5,10.5,25.2,.65)
    # Elliptic meridian, ruled webs between three shrinking laminated ribs.
    for j in range(24):
        def point(i):
            a = i*pi/48
            return 1.5+8.5*cos(a),25.85+10*sin(a)
        b,y = point(j)
        a,h = point(j+1)
        def strip(u,v,lo,hi):
            m = wedge(a,b,y+lo,hi-lo,u,v)
            m.vertices[:,1] += (b-m.vertices[:,0])*(h-y)/(b-a)
            return m
        for t in (-.8,0,.8):
            yield 'lamina',strip(t-.045,t+.045,0,.62)
        for i in range(20):
            u = i/10-1
            yield 'honey' if (i+j//4)%2 else 'cream',strip(u,u+.1,.62,.76)
        yield 'copper' if j%6==0 else 'slate',strip(-1,1,.76,.94)
    yield 'boss',wedge(.9,1.5,35.85,.94)
    for i in range(3):
        yield 'spirepost',wedge(1,1.4,36.79,4,i*.7-.8,i*.7-.6)
    yield 'gold',wedge(.85,1.55,40.79,.32)
    for a,b,h,k in [(2.5,1.24,41.11,42),(1.24,.08,42,53)]:
        m = wedge(b,a,h,.22)
        m.vertices[:,1] += (a-m.vertices[:,0])*(k-h)/(a-b)
        yield 'copper',m


def crossing():
    yield 'ishi',block(-10,10,0,.6,-10,10)
    for j in range(80):
        yield 'board',block(-10,10,.6,.8,j/4-10,j/4-9.75)
    for n in range(8):
        if n%2:
            yield from turn(pendentive(),n)
        else:
            yield from turn(lights(),n)
        yield from turn(dome(),n)
    yield 'gold',block(-.09,.09,52.9,56,-.09,.09)
    yield 'gold',block(-1,1,54.8,55,-.09,.09)


def lights():
    for i in range(-4,5):
        yield 'jamb',block(9.54,9.96,21,25.2,i-.12,i+.12)
    for j in range(1,4):
        yield 'gold',block(9.96,10.05,21+j,21+j+.09,-4.1,4.1)


def members():
    yield from crossing()
    for n in range(0,8,2):
        yield from turn(arm(),n)
