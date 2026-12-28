"""Ryogoku-inspired octagonal timber sumo arena, speculative, Y up in metres."""
from math import pi, tan, cos
import trimesh
from .kigumi import block
from .kelantan import slope
from .woolhall import cut_stock


def yoke():
    """Through drift, diamond section diminishing toward +Z; pull toward -Z."""
    for role,a,b,bottom,top in [('sling',-.18,.18,-.44,5),
                                ('fork',-.42,-.18,-1,.44),('fork',.18,.42,-1,.44)]:
        m = cut_stock([-.42,-.1,.1,.42],[bottom,-.1,.1,top],[a,b],
                      lambda i,j,k:not (i==j==1))
        x,y,z = m.vertices.T
        bore = (abs(x)<.2)&(abs(y)<.2)
        x[bore],y[bore] = (x[bore]-y[bore])*(1-.32*z[bore]),(x[bore]+y[bore])*(1-.32*z[bore])
        yield role,m
    pin = block(-.1,.1,-.1,.1,-.66,.66)
    x,y,z = pin.vertices.T
    x[:],y[:] = (x-y)*(1-.32*z),(x+y)*(1-.32*z)
    yield 'drift',pin


def fan(a,b,r,R,h,H,t,k=tan(pi/8)):
    """Fraction of a polygon facet, mitred ends and pitched upper surface."""
    m = block(a,b,h,h+t,r,R)
    x,y,z = m.vertices.T
    x[:] *= k*z
    y[:] += (z-r)*(H-h)/(R-r)
    return m


def sector():
    yield "foundation",fan(-1,1,6,32,-.6,-.6,.6)
    yield 'ishi',fan(-1,1,30,32,0,0,.5)
    for j in range(12):
        r,h = 6+2*j,.6*(j+1)
        n = 2+j//2
        for side in (-1,1):
            def piece(a,b,d,e,y,t):
                m = fan(a,b,r+d,r+e,h+y,h+y,t)
                return m.apply_scale([side,1,1])
            # Parallel-sided centre stair within the widening fan.
            for i in range(n):
                a,b = i/n,(i+1)/n
                def bay(u,v,d,e,y,t):
                    m = piece(a+u/n,a+v/n,d,e,y,t)
                    x,_,z = m.vertices.T
                    x[:] += side*.8*(1-abs(x)/(tan(pi/8)*z))
                    return m
                yield 'mat',bay(0,1,0,2,-.16,.16)
                yield 'rail',bay(.96,1,0,2,.3,.07)
                yield 'rail',bay(0,.96,1.91,2,.3,.07)
                for d in (0,1.81):
                    yield 'peg',bay(.96,1,d,d+.1,0,.3)
                for u in (.08,.53):
                    for d in (.16,1.04):
                        yield 'zabuton',bay(u,u+.35,d,d+.67,0,.09)
                yield 'sleeper',bay(.39,.61,.8,1.2,-h,h-.16)
        for i in range(4):
            yield 'tread',block(-.8,.8,0,h-.45+.15*i,r+i*.5,r+.5+i*.5)
    for i in range(-2,3):
        x = i*5
        yield 'post',block(x-.34,x+.34,.5,13,30.25,30.93)
        for j in range(3):
            w = .42+.24*j
            yield 'hijiki',block(x-w,x+w,12+j*.33,12.33+j*.33,29.6-w,31+w)
        yield 'lantern',block(x-.4,x+.4,9,10.5,31,31.8)
        yield 'hood',block(x-.5,x+.5,10.5,10.7,30.9,31.9)
    for i in range(4):
        x = i*5-10
        yield 'plaster',block(x+.34,x+4.66,7.2,12,30.4,30.6)
        if i in (0,3):
            yield 'plaster',block(x+.34,x+4.66,.5,7.2,30.4,30.6)
        for j in range(15):
            yield 'renji',block(x+.4+j*.28,x+.49+j*.28,7.2,11,30.6,30.74)
    yield 'sill',fan(-1,1,30,31.2,13,13,.45)
    for i in range(25):
        a = -1+i*.08
        yield 'rafter',fan(a,a+.032,7,33,20,12.85,.4)
    for j in range(28):
        r = 7+j
        h = 20.4-.275*j
        for i in range(48):
            a = -1+i/24
            yield 'kawara',fan(a,a+1/24,r,r+1,h,h-.275,.14)
    yield 'gable',fan(-1,1,7,7.25,20.54,20.54,2)
    for i in range(15):
        a = -1+i*2/15
        yield 'renji',fan(a,a+.06,7.25,7.4,20.54,20.54,2)
    for j in range(12):
        for i in range(20):
            a = -1+i*.1
            yield 'cap',fan(a,a+.1,.5+.75*j,1.25+.75*j,26-.4*j,25.6-.4*j,.16)


def members():
    plug = trimesh.creation.cylinder(.5/cos(pi/8),.6,sections=8)
    plug.apply_transform(trimesh.transformations.rotation_matrix(pi/8,[0,0,1]))
    plug.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    yield "floor",plug.apply_translation([0,-.3,0])
    yield 'clay',block(-3.4,3.4,0,.65,-3.4,3.4)
    for i in range(64):
        yield 'tawara',fan(-1,1,2.2,2.35,.65,.75,.1,tan(pi/64)).apply_transform(
            trimesh.transformations.rotation_matrix(i*pi/32,[0,1,0]))
    for i in range(8):
        rot = trimesh.transformations.rotation_matrix(i*pi/4,[0,1,0])
        m = fan(-1,1,.5,6,-.6,-.6,.6)
        yield "floor",m.apply_transform(rot)
        for role,m in sector():
            yield role,m.apply_transform(rot)
    yield 'finial',block(-.5,.5,25.8,27,-.5,.5)
    for z in (-2.8,2.8):
        yield 'truss',block(-15.5,15.5,17,17.8,z-.5,z+.5)
        yield 'carrier',block(-3.6,3.6,10.5,11,z-.5,z+.5)
        for s in (-1,1):
            for role,m in yoke():
                yield role,m.apply_translation([s*2.8,12,z])
            yield 'raker',slope(30*s,15*s,13.45,16.55,z-.34,.68,.45)
            yield "strut",block(7*s-.32,7*s+.32,17.8,20,z-.33,z+.33)
    yield 'crown',block(-3.6,3.6,10.2,10.5,-3.6,3.6)
    for i,colour in enumerate(('white','red','black','green')):
        rot = trimesh.transformations.rotation_matrix(i*pi/2,[0,1,0])
        for j in range(10):
            for l in range(32):
                a = -1+l/16
                yield 'copper',fan(a,a+1/16,3.6+.25*j,3.85+.25*j,10.2-.22*j,9.98-.22*j,.25,1).apply_transform(rot)
        yield 'valance',fan(-1,1,5,5.2,7,7,1.8,1).apply_transform(rot)
        for l in range(9):
            x = 4.4+.07*l
            yield colour,block(x,x+.066,4.4+abs(l-4)*.08,7,4.88,5.1).apply_transform(rot)
