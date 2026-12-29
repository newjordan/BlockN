"""Azusa — imaginary spring yatai bow drill. Y up, metres, front -Z.
Two closed chains share the arrow nock. Hinged bow, not elastic simulation.
"""
import numpy as np
import trimesh
from . import renritsu
from .garan import place
from .gion_hashigo import eye
from .kigumi import block
from .nagoya_enso import rod
from .takayama_shishi import oval
from .yamahoko import float_frame

SITES = [(20+11*i,18.8,-32-1.4*abs(i)) for i in range(-5,6)]
ARM = 1.55


def stock(k,r=.095):
    if k<2:
        for z in ((-.215,.215) if not k else (0,)):
            half = .085 if not k else .12
            m = eye(-z,half,r+.004*k,.21,ARM-.21)
            v = m.vertices
            v[:] = v[:,[2,1,0]]*[1,1,-1]
            yield ('fork','wrist')[k],m
        if not k:
            yield 'peg',rod(0,-.34,.34,r)
            for z in (-.42,.34):
                yield 'capnut',rod(0,z,z+.08,.16)
            yield 'shoulder',rod(ARM,-.32,.96,.19)
        else:
            yield oval('hand',[ARM,0,-.15],[.25,.24,.35])
    elif k==2:
        yield 'shaft',block(0,3.94,-.038,.038,-.48,-.4)
        for s in (-1,1):
            for i in range(9):
                x = .14+.065*i
                m = block(x,x+.06,-.03,.03,-.48,-.4)
                m.vertices[:,1] += s*(.04+.13*(x+.06-m.vertices[:,0])/.06)
                yield 'feather',m
        m = block(3.94,4.28,-.17,.17,-.5,-.38)
        m.vertices[:,1] *= (4.3-m.vertices[:,0])/.36
        yield 'gilt',m
    elif k<5:
        # Three curved bamboo laminations, with matching mitres at all stations.
        for i in range(24):
            for j in range(3):
                y = (j-1)*.055
                m = block(i*.15,(i+1)*.15,y-.0275,y+.0275,-.1,.1)
                u = m.vertices[:,0]/3.6
                m.vertices[:,1] += (-1)**k*.27*np.sin(np.pi*u)
                yield ('gilt' if i%6==0 else ('ink','bamboo','rouge')[j]),m
        yield 'tip',rod(3.6,-.41,.14,.083)
    else:
        yield 'hemp',block(0,3.4,-.022,.022,-.41,-.366)


def groups(t):
    for i,site in enumerate(SITES):
        zero = t*0
        x = .175+.825*np.cos(t*np.pi/5+i*np.pi/5)
        nock = site+np.column_stack([x,zero,zero])
        a = np.arccos((x+1.6)/(2*ARM))
        elbow = nock-ARM*np.column_stack([np.cos(a),np.sin(a),zero])
        grip = np.broadcast_to(np.add(site,[2.5,0,0]),nock.shape)
        # Subtract the two tip circle equations to get the radical axis.
        d = 2.5-x
        run = (d*d+3.4**2-3.6**2)/(2*d)
        rise = np.sqrt(3.4**2-run**2)
        b,c = np.arctan2(rise,run-d),np.arctan2(rise,run)
        for k,(p,w) in enumerate(((elbow,np.pi-a),(elbow,a),(nock,None),
                                  (grip,b),(grip,-b),(nock,c),(nock,-c))):
            yield p,w,lambda k=k: stock(k)


def moving():
    for p,w,parts in groups(np.array([0.])):
        for role,m in parts():
            if w is not None:
                m.apply_transform(trimesh.transformations.rotation_matrix(w[0],[0,0,1]))
            yield role,m.apply_translation(p[0])


def archer(color):
    for x in (-1.6,1.6):
        yield 'outrigger',block(x-.19,x+.19,-4.82,-4.42,.4,7)
    for i in range(25):
        x = -3+i*.24
        yield 'board',block(x,x+.24,-4.42,-4.22,.31,4.8)
    for i in range(27):
        w = 1.73-.028*i
        yield 'gilt' if 11<=i<14 else color,block(-.76-w,-.76+w,-4.22+.17*i,-4.05+.17*i,.87,2.78)
    yield 'sleeve',block(.14,2.5,-.58,.18,.61,1.62)
    yield oval('hand',[2.5,0,.36],[.32,.32,.54])
    yield oval('face',[-.61,1.29,1.49],[.96,1.04,.89])
    yield oval('ink',[-.84,1.94,1.71],[1.04,.73,.96])
    yield oval('ink',[-1.16,2.82,1.82],[.43,.56,.46])
    for x in (-.77,-.06):
        yield oval('ink',[x,1.36,.68 if x<-.5 else .78],[.14,.062,.09])
    yield oval('rouge',[-.32,.91,.73],[.18,.046,.08])


def members():
    yield from renritsu.members()
    yield 'yard',block(-44,84,-.4,0,-45,-12)
    for i,(x,y,z) in enumerate(SITES):
        color = ('jade','rouge','indigo')[i%3]
        yield from place(float_frame(color),x,z+8,scale=2)
        for role,m in archer(color):
            yield role,m.apply_translation([x,y,z])
    yield from moving()
