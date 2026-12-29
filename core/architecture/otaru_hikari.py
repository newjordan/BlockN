"""Hikari: Otaru winter glass exposition, speculative hinoki lanterns. Y up, metres."""
from math import cos, sin, pi
from .akita import rod
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def spider():
    """Four pane corners sandwiched by bored crosses. Tapered cotter bears on outer face."""
    grid = [-.49,-.19,-.09,.09,.19,.49]
    for role,z in [('back',.05),('face',-.17)]:
        yield role,cut_stock(grid,grid,[z,z+.12],lambda i,j,k:
            (i not in (0,4) or j not in (0,4)) and not i==j==2)
    bolt = cut_stock([-.18,-.09,-.04,.04,.09,.18],[-.18,-.09,.09,.18],[-.4,-.28,-.17,.17,.29],
                     lambda i,j,k: k==3 or (j==1 and 1<=i<=3 and not (i==2 and k==1)))
    key = block(-.04,.04,-.33,.33,-.28,-.17)
    for m in (bolt,key):
        for p in m.vertices:
            if p[2]==-.28:
                p[2] -= p[1]*.18
    yield 'bolt',bolt
    yield 'kusabi',key


def facade(r,h,level):
    # Two courses of clerestory; the ground floor remains open below the lights.
    base = h-6
    for x in range(-r,r,3):
        yield 'post',block(x-.24,x+.24,0 if not level else base,h,-r+.51,-r+.99)
        yield 'brace',rod((x,h-2,-r+.75),(x+1.5,h,-r+.75),.13)
        for j in range(2):
            y = base+3*j
            yield ('ice','blue','amber','blue')[(x//3+j+level)%4],block(x+.11,x+2.89,y+.11,y+2.89,-r-.05,-r+.05)
        if x>-r:
            yield 'standoff',block(x-.16,x+.16,base+2.84,base+3.16,-r+.29,-r+.51)
            for role,m in spider():
                yield role,m.apply_translation([x,base+3,-r])
    for y in (base,h):
        yield 'rail',block(-r,r,y-.16,y+.16,-r-.16,-r+1)
    # Ruled trapezoid sectors from kicked eaves to the next inset square.
    inner = r-3
    def point(u,t):
        a = r+1.5-4.5*t
        return (u*a,h+4*t*t,-a)
    n = 4*r
    for i in range(-n,n):
        u = i/n
        for j in range(6):
            t = j/6
            m = block(u,u+1/n,.16,.26,t,t+1/6)
            for p in m.vertices:
                x,y,z = point(p[0],p[2])
                p[:] = x,y+p[1],z
            yield 'snow' if j==0 or i%6==0 else ('azure' if (i//6+j)%3 else 'ice'),m
            if i%6==0:
                yield 'rafter',rod(point(u,t),point(u,t+1/6),.16)
    for j in range(7):
        a = r+1.5-.75*j
        y = h+4*(j/6)**2
        yield 'rib',block(-a,a,y-.17,y+.16,-a-.12,-a+.12)
    for x in range(-inner,inner,3):
        yield 'knee',rod((x,h,-r+.75),(x,h+4,-inner+.75),.26)


def tower(levels):
    for i in range(104):
        yield 'board',block(-13,13,-.32,0,i*.25-13,i*.25-12.75)
    for level in range(levels):
        r,h = 12-3*level,11+10*level
        for turn in range(4):
            yield from place(facade(r,h,level),0,0,turn)
    # Close the lantern with a steep crystal cap; four arrises carry its spire.
    a = r-3
    for turn in range(4):
        panel = block(-1,1,0,.2,0,1)
        for p in panel.vertices:
            b = a-(a-.4)*p[2]
            p[:] = p[0]*b,h+4+8*p[2]+p[1],-b
        yield from place([('amber',panel),('ridge',rod((-a,h+4,-a),(-.4,h+12,-.4),.23))],0,0,turn)
    yield 'spire',block(-.4,.4,-.01,h+17,-.4,.4)
    # Suspended six-point hoarfrost chandeliers, alternating long and short drops.
    for j in range(6):
        for i in range(6):
            t = i*pi/3
            x,z = 6*cos(t),6*sin(t)
            y = 5+2*j+i%2
            if not j:
                yield 'carrier',rod((0,15.9,0),(x,15.9,z),.12)
                yield 'wire',rod((x,y,z),(x,15.9,z),.035)
            for k in range(6):
                angle = k*pi/3
                for d in (-1,1):
                    yield 'amber' if j%2 else 'ice',rod((x,y+d*.83,z),(x+.52*cos(angle),y,z+.52*sin(angle)),.086)


def members():
    yield 'snow',block(-57,57,-1,-.32,-57,57)
    for x,z,n in [(0,0,3),(-34,0,2),(34,0,2),(-17,-34,1),(17,-34,1),(-17,34,2),(17,34,2)]:
        yield from place(tower(n),x,z)
    for s in (-1,1):
        yield 'walk',block(s*17-4,s*17+4,-.32,0,-3,3)
        for t in (-1,1):
            yield 'walk',block(s*17-3,s*17+3,-.32,0,t*12-9,t*12+9)
