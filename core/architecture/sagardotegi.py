"""Txotx! Imagined Basque press palace. Metres, Y up.
Three selectable fulcrums per lagar; split retainers shown seated before
binding. Static stone ballast, ideal cylindrical contact at the pomace bed.
"""
from math import cos, sin, tan, pi
import numpy as np
import trimesh
from .akita import rod
from .hida_school import sector
from .kigumi import block


def eye(depth):
    m = trimesh.creation.annulus(.218,.5,height=depth,sections=48)
    p = m.vertices[:,:2]
    outer = np.linalg.norm(p,axis=1)>.4
    p[outer] *= .5/abs(p[outer]).max(axis=1)[:,None]
    return m


def keeper(start):
    vertices,faces = [],[]
    for j in range(25):
        a = start+j*pi/24
        for r,z in ((.14,-1.25),(.39,-1.25),(.39,-1.11),(.14,-1.11)):
            vertices.append([r*cos(a),r*sin(a),z])
        if j:
            for k in range(4):
                u,v = 4*j+k,4*j+(k+1)%4
                faces.extend([(u-4,v-4,u),(u,v-4,v)])
    faces.extend([(0,2,1),(0,3,2),(96,97,98),(96,98,99)])
    m = trimesh.Trimesh(vertices,faces,process=False)
    m.fix_normals()
    return m


def ladder(level,a):
    if level not in (3,4,5) or not 0<=a<=.18:
        raise ValueError('press setting')
    for s in (-1,1):
        z = s*.81
        yield 'heel',block(-.5,.5,0,2.5,z-.3,z+.3)
        for h in (3,4,5):
            yield 'rung',eye(.6).apply_translation([0,h,z])
    rot = trimesh.transformations.rotation_matrix(a,[0,0,1])
    for role,m in [('hub',eye(1)),('lever',block(.5,16,-.5,.5,-.5,.5)),
                   ('butt',block(-1.5,-.5,-.5,.5,-.5,.5))]:
        yield role,m.apply_transform(rot).apply_translation([0,level,0])
    profile = [(0,-1.38),(.215,-1.38),(.215,-1.25),(.14,-1.25),(.14,-1.11),
               (.215,-1.11),(.215,1.11),(.39,1.11),(.39,1.29),(0,1.29)]
    yield 'axle',trimesh.creation.revolve(profile,sections=48).apply_translation([0,level,0])
    for start in (0,pi):
        yield 'keeper',keeper(start).apply_translation([0,level,0])


def press(h,a):
    yield from ladder(h,a)
    y = h+4*tan(a)-.75/cos(a)
    yield 'roller',rod((4,y,-1.6),(4,y,1.6),.25)
    yield 'platen',block(2,6,y-.55,y-.25,-2,2)
    for j in range(12):
        d = (y-.85)/12
        yield 'apple' if j%2 else 'mat',block(2.2,5.8,.3+j*d,.3+(j+1)*d,-1.8,1.8)
    yield 'tray',block(1.8,6.2,0,.3,-2.2,2.2)
    x,b = 15*cos(a),h+15*sin(a)
    yield 'ishi',block(x-1,x+1,b-2.8,b-1.6,-1,1)
    for s in (-1,1):
        yield 'rope',rod((x,b-1.6,s*.6),(x,b+.59,s*.6),.1)
    yield 'rope',rod((x,b+.59,-.6),(x,b+.59,.6),.1)


def nave(h):
    for z in range(-30,31,5):
        yield 'tie',block(-11.5,11.5,h-.6,h,z-.22,z+.22)
        yield 'king',block(-.25,.25,h,h+6,z-.22,z+.22)
        for s in (-1,1):
            x = 11*s
            yield 'post',block(x-.32,x+.32,0,h-.6,z-.32,z+.32)
            yield 'knee',rod((x,h-4,z),(7*s,h-.6,z),.26)
            yield 'strut',rod((0,h+.3,z),(6*s,h+3,z),.21)
            for j in range(1,6):
                u = 2*j*s
                if abs(z)==30:
                    yield 'stud',block(u-.13,u+.13,h,h+6-j,z-.16,z+.16)
                    panel = block(2*j-2,2*j,h,h+1,.18,.27)
                    p,q,r = panel.vertices.T
                    q[:] = h+(q-h)*(6-p/2)
                    p[:] *= s
                    r[:] = z-np.sign(z)*r
                    if np.sign(z)==s:
                        panel.invert()
                    yield 'plaster',panel
    for s in (-1,1):
        def pitch(m):
            x,y,_ = m.vertices.T
            y[:] += h+6-x*.5
            return m.apply_scale([s,1,1])
        for j in range(125):
            z = j/2-31
            yield 'rafter',pitch(block(0,12,0,.32,z-.09,z+.09))
        plate = block(10.7,11.3,h,h+1,-31,31)
        x,y,_ = plate.vertices.T
        y[:] = h+(y-h)*(6-x*.5)
        yield "wallplate",plate.apply_scale([s,1,1])
        for j in range(8):
            yield 'purlin',pitch(block(j*1.4,j*1.4+.26,-.25,0,-31,31))
        for i in range(40):
            for j in range(207):
                z = j*.3-31.05
                role = ('clay','ochre','rust')[(i*i+7*j+j//7)%3]
                yield role,pitch(block(.3*i,.3*(i+1),.32,.42,z,z+.298))
        for z in (-30,30):
            for k in range(4):
                x = s*(4+k*2)
                yield 'pier',block(x-.17,x+.17,0,h-.6,z-.17,z+.17)
                for j in range(12):
                    u = x+s*j/6
                    yield 'screen',block(u-.042,u+.042,1,h-.6,z-.1,z+.1)
            for y in (.9,h*.55):
                yield 'rail',block(8*s-4,8*s+4,y,y+.22,z-.17,z+.17)
    for z in (-12,12):
        for role,m in press(3+(h+int(z>0))%3,.12 if z<0 else .02):
            yield role,m.apply_translation([-7,0,z])
    for z in (-26,-21,-4,4,21,26):
        for x in (-8,8):
            for i in range(32):
                u = i*pi/16
                yield 'stave',sector(1.45,1.6,0,4,u,u+pi/16).apply_translation([x,0,z])
                for y in (.32,2,3.6):
                    yield 'hoop',sector(1.6,1.67,y,.16,u,u+pi/16).apply_translation([x,0,z])
            yield 'lid',rod((x,3.89,z),(x,4,z),1.45)


def members():
    yield 'ishi',block(-36,36,-1,-.2,-31,31)
    for i in range(248):
        yield 'board',block(-36,36,-.2,0,i/4-31,i/4-30.75)
    for x,h in ((-24,10),(0,17),(24,11)):
        for role,m in nave(h):
            yield role,m.apply_translation([x,0,0])
