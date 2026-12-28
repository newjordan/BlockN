"""Chachapoyas-inspired hill village. Speculative reciprocal roofs, Y up, metres."""
from math import pi, sin, cos
from .garan import place
from .kigumi import block
from .tana import panel
from .woolhall import cut_stock
from .stave import _round_stock


def turn(m,a):
    x,z = m.vertices[:,[0,2]].T
    m.vertices[:,0] = x*cos(a)+z*sin(a)
    m.vertices[:,2] = z*cos(a)-x*sin(a)
    return m


def crown():
    # Tangent beams cross at +/-1.6 tan(pi/8). Flatten opposite faces
    # over the entire crossing rhombus, keeping solid shoulders both ends.
    for i in range(8):
        m = cut_stock([-1.12,-.92,-.40,.40,.92,5.72],[-.32,0,.32],[1.5,1.7],
                      lambda j,k,l: (j,k) not in ((1,0),(3,1)))
        x,y,z = m.vertices.T
        mid = y==0
        y += 6.4-.30*x
        y[mid & (abs(x)<=.92)] = 6.4
        yield ('sun' if i%2 else 'earth'),turn(m,i*pi/4)


def frame():
    yield from crown()
    for i in range(8):
        post = block(5.25,5.65,0,1,1.42,1.78)
        x,y,_ = post.vertices.T
        y *= 6.08-.30*x
        yield 'column',turn(post,i*pi/4)
        riser = block(1.1,1.3,0,1,1.51,1.69)
        x,y,_ = riser.vertices.T
        y[y==0] = 6.72-.30*x[y==0]
        y[y==1] = 7.02
        yield 'riser',turn(riser,i*pi/4)


def bay(i):
    for j in range(12):
        yield 'board',panel(.17+.5*j,.67+.5*j,-1,1,-.15,.15)
    yield 'ishi',panel(.17,6.6,-1,1,-.68,.53)
    # Door to south (+Z); alternate vent bays under a zigzag frieze.
    for j in range(10):
        if i==12 and 1<=j<=8:
            continue
        u = -.99+.2*j
        yield 'wall',panel(6,6.17,u,u+.18,0,2.1 if i%3==0 and i!=12 else 3.2)
        if i%3==0 and i!=12:
            yield 'screen',panel(6.02,6.1,u,u+.07,2.1,1.1)
    if i==12:
        yield 'lintel',panel(5.91,6.24,-.8,.8,2.45,.75)
    for j in range(8):
        u = -1+j*.25
        yield 'plaster',panel(6,6.17,u,u+.25,3.2,1.65)
        m = panel(6.17,6.22,u,u+.25,3.27,.15)
        m.vertices[:,1] += .38*(1-abs(m.vertices[:,0])/(6.22*.13165))
        yield 'ochre',m
    yield 'belt',panel(5.87,6.26,-1,1,4.85,.18)
    yield 'collar',panel(1.78,2.18,-1,1,7.02,.23)
    yield 'vent',panel(1.8,1.90,-.18,.18,7.25,1.38)
    yield 'belt',panel(1.74,1.90,-1,1,8.63,.2)
    for a,b,h,pitch,n in [(2,7.4,7.25,(7.25-5.03)/4.26,18),(.08,2.58,10.65,1,9)]:
        yield 'rafter',panel(a,b,-.18,.18,h,.17,pitch)
        for j in range(n):
            r = a+(b-a)*j/n
            for k in range(3):
                u = -1+2*k/3
                yield ('straw' if (i+j+3*k)%5 else 'reed'),panel(
                    r,r+(b-a)/n,u,u+.665,h+.17-pitch*(r-a),.18,pitch)
    if i not in (11,12,13):
        yield 'bench',panel(4.5,5,-1,1,.44,.11)
        for u in (-.8,.6):
            yield 'leg',panel(4.55,4.95,u,u+.2,0,.44)


def house():
    yield from frame()
    for i in range(24):
        for role,m in bay(i):
            yield role,turn(m,i*pi/12)
    yield 'finial',_round_stock((0,10.5,0),(0,11.45,0),.12)
    yield 'hearth',_round_stock((0,0,0),(0,.26,0),1.2)
    yield "threshold",block(-.68,.68,-.15,0,6.17,6.6)
    for i in range(4):
        yield 'tread',block(-.68,.68,-.68,-.17*i,6.6+.34*i,6.94+.34*i)


def members():
    yield from place(house(),0,0,scale=1.65)
    for i in range(1,10):
        a = i*pi/5
        for role,m in house():
            yield role,turn(m,pi+a).apply_translation([26*sin(a),0,26*cos(a)])
