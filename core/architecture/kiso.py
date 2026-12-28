"""Kiso forest railway study. Radial bents, chordal stringers, 762 mm gauge."""
from math import sin, cos
import trimesh
from .kigumi import block, wedged_bent

R = 65
STEP = 3.6 / R


def point(i, x, y):
    return [(R+x)*cos(i*STEP)-R, y, -(R+x)*sin(i*STEP)]


def radial(i, stock):
    turn = trimesh.transformations.rotation_matrix(i*STEP, [0,1,0])
    for role,m in stock:
        yield role,m.apply_transform(turn).apply_translation(point(i,0,0))


def chord(role, i, j, x, width, y, height, slope=0):
    m = block(x-width/2,x+width/2,y,y+height,0,1)
    # Local +Z runs toward decreasing station. Miter both ends on radial planes.
    for v in m.vertices:
        v[:] = point(i if v[2] else j,v[0],v[1]+slope*v[0])
    return role,m


def lifts(i):
    return 6-int(abs(i)/4)


def tower(i):
    for s in (-1,1):
        x = s*1.6
        yield 'ishi',block(x-.52,x+.52,-4*lifts(i)-.8,-4*lifts(i),-.6,.6)
    for k in range(lifts(i)):
        y = -4*(k+1)
        yield from wedged_bent(1.6,0,y,y+3.6)
        yield 'cap',block(-2,2,y+3.6,y+4,-.28,.28)
        for s in (-1,1):
            m = block(-1.76,1.76,y+.21,y+.45,s*.28-.08,s*.28+.08)
            m.vertices[:,1] += (1.4+s*m.vertices[:,0])*.76
            yield 'brace',m
            for a in (-1,1):
                h = y+.33+(1.4+s*a*1.6)*.76
                yield 'pin',trimesh.creation.cylinder(.055,sections=10,
                    segment=[[a*1.6,h,s*.13],[a*1.6,h,s*.39]])


def portal():
    yield from wedged_bent(1.65,0,.54,4.75)
    for s in (-1,1):
        x = s*1.65
        yield 'shoe',block(x-.27,x+.27,.36,.54,-.25,.25)
        m = block(x-.2,x+.2,4.75,5.65,-.18,.18)
        top = m.vertices[:,1]>5
        m.vertices[top,1] -= .36*m.vertices[top,0]
        yield 'packer',m
    m = block(-2.45,2.45,5.65,5.93,-.18,.18)
    m.vertices[:,1] -= .36*m.vertices[:,0]
    yield 'rafter',m


def track(i):
    for s in (-1,1):
        for x in (.46,1.65):
            yield chord('stringer',i,i+1,x*s,.4,0,.36)
        for x,w,y,h in [(.431,.15,.56,.03),(.431,.036,.59,.09),(.431,.1,.68,.05)]:
            for n in range(6):
                yield chord('steel',i+n/6,i+(n+1)/6,s*x,w,y,h)
    for n in range(6):
        t = i+(n+.5)/6
        yield from radial(t,[('sleeper',block(-1.25,1.25,.36,.56,-.115,.115))])
        for s in (-1,1):
            for x in (.34,.522):
                yield from radial(t,[('spike',block(s*x-.023,s*x+.023,.52,.61,-.025,.025))])


def members():
    for i in range(-20,21):
        yield from radial(i,tower(i))
        if abs(i)>=14:
            yield from radial(i,portal())
        if i==20:
            break
        yield from track(i)
        for k in range(min(lifts(i),lifts(i+1))):
            for s in (-1,1):
                x = s*1.88
                m = block(x-.08,x+.08,-.13,.13,0,1)
                for v in m.vertices:
                    h = -4*k-2.3+(v[2]-.5)*3*(-1)**(i+k)
                    v[:] = point(i+1-v[2],v[0],h+v[1])
                yield 'wind',m
        if i < -14 or i>=14:
            for n in range(32):
                yield chord('snow',i,i+1,(n-15.5)*.15,.15,5.93,.16,-.36)
            for n in range(17):
                yield chord('board',i,i+1,-1.91,.12,.55+n*.3,.287)
