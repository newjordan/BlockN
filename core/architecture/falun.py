"""Falun-inspired rod works. Speculative triple pump viaduct, metres Y up."""
from math import atan2, cos, sin, hypot, sqrt, pi
import trimesh
from .garan import place, slope
from .hakama_shoro import rod
from .kanda import bored
from .kigumi import block
from .okamoto import bar


def link(p,q,z):
    dx,dy = q[0]-p[0],q[1]-p[1]
    turn = trimesh.transformations.rotation_matrix(atan2(dy,dx),[0,0,1])
    return bar(hypot(dx,dy)).apply_transform(turn).apply_translation([*p,z])


def relay(a):
    # A triangular draw brace fixes the angle between two independent arms.
    # Bottom crosshead constrained to the pump axis, not a circular arc.
    o = (0,10)
    u = (-3*sin(a),10+3*cos(a))
    v = (2.4*cos(a),10+2.4*sin(a))
    w = (2.4,v[1]-sqrt(49-(2.4-v[0])**2))
    yield 'upright',link(o,u,.17)
    yield 'rocker',link(o,v,-.17)
    yield 'bow',link(u,v,.84)
    yield 'pitman',link(v,w,-.51)
    for s in (-1,1):
        yield 'bearing',bored(-.55,.55,.48,s*.51,.3).apply_translation([*o,0])
    yield 'ram',bored(-2,.34,.29,-.17,.3).apply_transform(
        trimesh.transformations.rotation_matrix(pi/2,[0,0,1])).apply_translation([*w,0])
    for p,lo,hi in [(o,-.75,.75),(u,-.4,1.08),(v,-.74,1.08),(w,-.74,.06)]:
        yield 'pin',trimesh.creation.cylinder(.16,hi-lo,sections=32).apply_translation([*p,(lo+hi)/2])


def train(a):
    for i in range(5):
        x = 14*(i-2)
        yield from place(relay(a),x,0)
        if i<4:
            yield 'draw',bar(14).apply_translation([x-3*sin(a),10+3*cos(a),.51 if i%2 else -.17])


def gallery(a):
    yield from train(a)
    for x in range(-28,29,14):
        for s in (-1,1):
            z = s*.51
            yield 'standard',block(x-.5,x+.5,8,9.52,z-.15,z+.15)
        for i in range(24):
            t = i*pi/12
            yield 'stave',rod((x+2.4+.59*cos(t),0,-.17+.59*sin(t)),
                              (x+2.4+.59*cos(t),2,-.17+.59*sin(t)),.077)
        for h in (.14,1,1.86):
            yield 'hoop',trimesh.creation.annulus(.67,.72,height=.15).apply_transform(
                trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([x+2.4,h,-.17])
    for i in range(320):
        x = i*.2-32
        if abs((x+.1-2.4+7)%14-7)<.51:
            yield 'board',block(x,x+.2,7.7,8,-3,-.94)
            yield 'board',block(x,x+.2,7.7,8,.1,3)
        else:
            yield 'board',block(x,x+.2,7.7,8,-3,3)
    stations = [x-.6 if x in (-12,16) else x for x in range(-32,33,4)]
    for i,x in enumerate(stations):
        yield 'tie',block(x-.16,x+.16,7.3,7.7,-3.2,3.2)
        yield 'tie',block(x-.16,x+.16,14,14.4,-3.2,3.2)
        for s in (-1,1):
            z = s*2.8
            yield 'pillar',block(x-.22,x+.22,0,14,z-.22,z+.22)
            if i==len(stations)-1:
                continue
            end = stations[i+1]
            yield 'strut',rod((x,.4,z),(end,7.3,z),.16)
            yield 'strut',rod((x,7.3,z+s*.3),(end,.4,z+s*.3),.16)
            yield 'knee',rod((x,11.7,z),(x+1.8,14,z),.13)
    for s in (-1,1):
        for h in (8.52,9.12,14.4):
            yield 'rail',block(-32,32,h,h+.18,s*2.8-.12,s*2.8+.12)
        for i in range(160):
            x = i*.4-32
            yield 'picket',block(x,x+.09,8,9.12,s*2.8-.06,s*2.8+.06)
            for j in range(16):
                z = (j if s>0 else -j-1)*.25
                yield slope('shake',x,x+.4,z,z+.25,lambda x,z:17.38-abs(z),.14)
    yield 'ridge',block(-32,32,17.5,17.8,-.16,.16)


def headhouse(h):
    for x in (-4,4):
        for z in (-4,4):
            yield 'mast',block(x-.32,x+.32,0,h,z-.32,z+.32)
    for j in range(5):
        y = h*j/5
        for i in range(40):
            yield 'board',block(-4.4,4.4,y,y+.2,i*.22-4.4,i*.22-4.18)
        for s in (-1,1):
            for i in range(44):
                u = i*.2-4.4
                window = abs(u+.1)<2.5 and j>0
                for b,t in ([(0,1.1),(3.6,h/5)] if window else [(0,h/5)]):
                    yield 'red',block(u,u+.19,y+b,y+t,s*4.45-.05,s*4.45+.05)
                    yield 'red',block(s*4.45-.05,s*4.45+.05,y+b,y+t,u,u+.19)
                if window and i%3==0:
                    yield 'trim',block(u,u+.08,y+1.1,y+3.6,s*4.45-.06,s*4.45+.06)
                    yield 'trim',block(s*4.45-.06,s*4.45+.06,y+1.1,y+3.6,u,u+.08)
            yield 'trim',block(-4.6,4.6,y,y+.25,s*4.53-.06,s*4.53+.06)
            yield 'trim',block(s*4.53-.06,s*4.53+.06,y,y+.25,-4.6,4.6)
    for j in range(32):
        r = 5.5-.16*j
        for k in range(4):
            for i in range(10):
                m = block(i*.2-1,i*.2-.8,0,.32,r-.16,r)
                m.vertices[:,0] *= m.vertices[:,2].copy()
                m.vertices[:,1] += h+(5.5-m.vertices[:,2])*1.9
                yield from place([('copper',m)],0,0,k)
    yield 'spire',rod((0,h+9.7,0),(0,h+13,0),.42)


def members():
    yield 'earth',block(-44,44,-1,0,-24,24)
    for i in (-1,0,1):
        yield from place(gallery(.24*i),0,16*i)
        yield from place(headhouse(30-6*abs(i)),36.5*(-1 if i else 1),16*i)
