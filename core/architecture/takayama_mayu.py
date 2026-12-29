"""Takayama Mayu — imagined silk guild procession, metres, Y up.
Local barrel axis Z turns to street X. Two cheeks cut on a cosine template
capture a shoe on the front generator. Reel speed prescribed independently;
the translating gold strand represents the live tangent, not accumulating yarn.
"""
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from . import renritsu, yamahoko
from .hikone_kaidan import journal
from .kigumi import block
from .nagoya_enso import rod

SITES = [(20+10*i,12,-24-.26*i*i) for i in range(-6,7)]
STROKE = 1.24


def ring(a,b,r,R,n=96):
    return trimesh.creation.annulus(r_min=r,r_max=R,height=b-a,sections=n).apply_translation([0,0,(a+b)/2])


def barrel(gap=.124):
    yield 'shaft',rod(0,-2.67,2.67,.18)
    yield 'heart',ring(-1.94,1.94,.18,.89,192)
    for s in (-1,1):
        m = ring(*sorted((0,s*1.94)),.89,1.15,192)
        x,y,z = m.vertices.T
        edge = abs(z)<.01
        z[edge] = STROKE*x[edge]/np.hypot(x[edge],y[edge])+s*gap
        yield 'cheek' if s<0 else 'bank',m
        for i in range(24):
            a = i*np.pi/12
            yield 'stud',rod(.99,*sorted((1.94*s,1.99*s)),.064).apply_transform(rotation_matrix(a,[0,0,1]))


def reel(color):
    yield 'shaft',rod(0,-2.67,2.67,.18)
    yield 'bobbin',ring(-1.62,1.62,.18,1.29)
    for i in range(54):
        a = -1.62+i*.06
        yield color if i%9 else 'gold',ring(a,a+.056,1.29,1.56)
    for s in (-1,1):
        lo,hi = sorted((s*1.62,s*1.81))
        yield 'hub',ring(lo,hi,.18,.4)
        yield 'gilt',ring(lo,hi,1.77,1.89)
        for i in range(18):
            yield 'ray',block(.4,1.77,-.055,.055,lo,hi).apply_transform(rotation_matrix(i*np.pi/9,[0,0,1]))


def guide(gap=.124):
    w = gap-.044
    yield 'shoe',block(-w,w,-.026,.026,-1.39,-.92)
    yield 'slide',journal(-.23,.23,.103,.34).apply_translation([0,0,-1.73])
    yield 'stem',block(-.068,.068,.34,1.31,-1.65,-1.47)
    eye = ring(-.08,.08,.058,.16).apply_transform(rotation_matrix(np.pi/2,[1,0,0]))
    yield 'eye',eye.apply_translation([0,1.39,-1.56])
    yield 'thread',trimesh.creation.cylinder(.031,segment=[[0,1.31,-1.56],[0,3.55,-1.56]])


def groups(t):
    for i,site in enumerate(SITES):
        a = 2*np.pi*t/5+(i-6)*np.pi/4+np.pi/2
        p = np.broadcast_to(site,(len(t),3))
        yield p,np.pi/2,a,barrel()
        yield p+[0,3.55,0],np.pi/2,-3*a,reel(('beni','jade','indigo')[i%3])
        yield p+np.column_stack([STROKE*np.cos(a),0*t,0*t]),0,None,guide()


def staging():
    yield 'platform',block(-2.56,2.56,-2.27,-2.02,-2.11,1.7)
    yield 'rail',journal(-2.48,2.48,.1).apply_translation([0,0,-1.73])
    for s in (-1,1):
        x = 2.23*s
        for h in (0,3.55):
            yield 'bearing',journal(x-.22,x+.22,.185,.43).apply_translation([0,h,0])
        for a,b in [(-2.02,-.43),(.43,3.12)]:
            yield 'pier',block(x-.22,x+.22,a,b,-.43,.43)
        yield 'socket',journal(x-.19,x+.19,.1,.35).apply_translation([0,0,-1.73])
        yield 'pier',block(x-.19,x+.19,-2.02,-.35,-2.08,-1.38)
        for i in range(7):
            y = -1.7+.83*i
            yield 'lantern',trimesh.creation.icosphere(subdivisions=1,radius=.34).apply_scale([1,1.22,1]).apply_translation([x,y,.77])


def fixed():
    yield from renritsu.members()
    yield 'street',block(-49,89,-.32,0,-42,-12)
    for i,(x,y,z) in enumerate(SITES):
        for role,m in yamahoko.float_frame(('beni','jade','indigo')[i%3]):
            if role=='crown':
                break
            yield role,m.apply_translation([x,0,z])
        for role,m in staging():
            yield role,m.apply_translation([x,y,z])


def members():
    yield from fixed()
    for p,yaw,a,stock in groups(np.zeros(1)):
        frame = rotation_matrix(yaw,[0,1,0])
        if a is not None:
            frame = frame@rotation_matrix(a[0],[0,0,1])
        frame[:3,3] = p[0]
        for role,m in stock:
            yield role,m.apply_transform(frame)
