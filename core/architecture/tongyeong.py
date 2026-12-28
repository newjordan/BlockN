"""Tongyeong-inspired naval muster court, conjectural drum frames (metres, Y up)."""
from math import pi, sin, cos
import trimesh
from core.architectural_geometry import extrude_profile
from .kigumi import block, mitesaki, sori


def turn(points,a):
    return [(x*cos(a)-y*sin(a),x*sin(a)+y*cos(a)) for x,y in points]


def collar():
    """Eight radial mitres; twin flares prevent opening across each seam."""
    a = pi/8
    half = [(0,1.91),(.21,1.84),(.21,2.20),(0,2.11)]
    mirror = [(-x,y) for x,y in half]
    right = turn([(0,1.6/cos(a)),*mirror,(0,2.12/cos(a))],-a)
    left = [(-x,y) for x,y in right]
    for i in range(8):
        angle = i*pi/4
        yield 'cheek' if i%2 else 'crown',extrude_profile(
            turn(right+left[::-1],angle),.36)
        yield 'bow',extrude_profile(turn(half+mirror[-2:0:-1],angle-a),.36)


def drum():
    for s in (-1,1):
        for role,m in collar():
            yield role,m.apply_translation([0,0,s*.85])
        yield 'foot',block(-1.25,1.25,-2.48,-2.12,s*.85-.28,s*.85+.28)
        yield 'hide',trimesh.creation.cylinder(1.6,.08,64).apply_translation([0,0,s*1.4])
        for j in range(48):
            x,y = turn([(0,1.49)],j*pi/24)[0]
            yield 'stud',trimesh.creation.cylinder(.04,.04,8).apply_translation([x,y,s*1.46])
    for i in range(64):
        p = [(r*sin(t),r*cos(t)) for r,t in ((1.46,0),(1.6,0),(1.6,pi/32),(1.46,pi/32))]
        yield 'stave',extrude_profile(turn(p,i*pi/32),2.72)


def hall(width,depth,levels,tower):
    yield 'base',block(-width-1,width+1,-1,0,-depth-1,depth+1)
    for i in range(5):
        yield 'tread',block(-3,3,-1,-.8+i*.2,-depth-3+i*.4,-depth-2.6+i*.4)
    for k in range(levels):
        w,d,h = width-2*k,depth-2*k,8*k
        for i in range(-4*w,4*w):
            yield 'board',block(i/4,i/4+.25,h,h+.2,-d,d)
        for x in range(-w,w+1,2):
            yield 'tie',block(x-.2,x+.2,h+7.6,h+8,-d-2,d+2)
            for s in (-1,1):
                z = d*s
                yield 'post',block(x-.23,x+.23,h,h+5.6,z-.23,z+.23)
                yield from mitesaki(x,h+5.6,z,s)
                if x<w and (not tower and (s==1 or abs(x+1)>4)):
                    yield 'paper',block(x,x+2,h+.2,h+5.6,z-.05,z+.05)
                    for j in range(10):
                        u = x+j/5
                        yield 'lattice',block(u,u+.055,h+.2,h+5.6,z-.1,z+.1)
        for s in (-1,1):
            for z in range(-d+2,d,2):
                yield 'post',block(w*s-.23,w*s+.23,h,h+7.6,z-.23,z+.23)
            for z in (d*s,(d+1.8)*s):
                yield 'plate',block(-w-.5,w+.5,h+7.4,h+7.6,z-.2,z+.2)
            if tower:
                for i in range(-4*w,4*w):
                    x = i/4
                    yield 'picket',block(x,x+.07,h+.2,h+1.25,d*s-.06,d*s+.06)
                yield 'rail',block(-w,w,h+1.25,h+1.4,d*s-.12,d*s+.12)
        last = k==levels-1
        yield from sori(w+3,d+3,d+2.96 if last else 4.6,5 if last else 2.4,h+8,rows=12)
        if last:
            yield 'ridge',block(d-w-.6,w-d+.6,h+13,h+13.5,-.21,.21)
        if tower:
            for role,m in drum():
                yield role,m.apply_translation([0,h+2.68,0])


def members():
    yield 'court',block(-39,39,-1.4,-1,-26,47)
    for x in (-26,26):
        for z in (-14,10):
            for role,m in hall(8,8,3 if z>0 else 2,True):
                yield role,m.apply_translation([x,0,z])
    for role,m in hall(32,8,2,False):
        yield role,m.apply_translation([0,0,35])
    for x in range(-24,25,6):
        for role,m in drum():
            yield role,m.apply_translation([x,2.68,31])
