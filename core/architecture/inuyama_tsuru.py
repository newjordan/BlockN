"""Inuyama Tsuru — speculative fishing-crane yama, metres, Y up.
A pair of cheeks on each rail traps the wrist horn. Its perpendicular
extension carries the black primaries; a separate nod lifts the catch.
"""
import numpy as np
from trimesh.transformations import rotation_matrix
from . import renritsu, yamahoko
from .nagoya_enso import beam, rod
from .kigumi import block
from .takayama_shishi import oval

SITES = [(20+12*i,14,-24-2*abs(i)) for i in range(-5,6)]


def rail(length,z,r=.065):
    m = beam(1,z,r)
    x = m.vertices[:,0]
    x[x>.601] += length-1.2
    x[np.isclose(x,.6)] = length/2
    return m


def pin(x,r=.065):
    yield 'peg',rod(x,-.31,.31,r)
    for z in (-.36,.31):
        yield 'button',rod(x,z,z+.05,.113)


def upright(length,r=.065):
    return rail(length,0,r).apply_transform(rotation_matrix(-np.pi/2,[0,0,1]))


def fork(top,r=.065):
    for z in (-.21,.21):
        yield 'lever' if top else 'toggle',rail(2.4 if top else 2,z,r)
    if top:
        for i in range(10):
            yield oval('ivory',[.25+.21*i,.06,.92],[.15,.13,.69+.045*i])


def wrist(r=.065):
    horn = rail(1.2,0,r)
    y = horn.vertices[:,1]
    y[np.isclose(y,.16)&(horn.vertices[:,0]<.17)] = .32
    yield 'horn',horn
    yield from pin(0,r)
    yield from pin(1.2,r)
    yield 'quill',block(-.16,.16,.32,2.48,-.08,.08)
    for i in range(12):
        h = .37+.18*i
        yield oval('ink',[-.01,h+.19,.65],[.109,.164,1.35-.005*i*i])
        yield oval('ivory',[-.14,h,.36],[.11,.16,.57])


def neck():
    yield 'throat',beam(0,0)
    yield oval('ivory',[.85,.11,0],[1,.26,.27])
    yield oval('ink',[1.79,.26,0],[.52,.41,.38])
    yield oval('beni',[1.8,.56,0],[.34,.18,.32])
    for s in (-1,1):
        yield oval('gold',[1.96,.32,s*.35],[.076,.076,.04])
    m = block(2.1,3.6,.1,.38,-.15,.15)
    v = m.vertices
    v[v[:,0]>3,1:] = (v[v[:,0]>3,1:] - [.24,0])*.19+[.24,0]
    yield 'gold',m


def catch():
    yield oval('vermilion',[0,-.52,0],[.24,.54,.18])
    for s in (-1,1):
        yield oval('ink',[0,-.24,s*.15],[.05,.05,.05])
        yield oval('gold',[s*.13,-1,0],[.18,.21,.05])


def groups(t):
    for j,site in enumerate(SITES):
        phase = np.pi*t/5+(j-5)*1.3
        a = .2-.85*np.cos(phase)
        x,y = 2.4*np.cos(a),2.4*np.sin(a)+.85
        h = np.hypot(x,y)
        b = np.arctan2(y,x)-np.arccos((h*h+4-1.44)/(4*h))
        d = np.arctan2(2*np.sin(b)-y,2*np.cos(b)-x)
        for s in (1,-1):
            p = np.broadcast_to(np.array(site)+[s*.91,0,0],(len(t),3))
            yaw = 0 if s==1 else np.pi
            for pos,angle,parts in [(p,a,fork(True)),(p-[0,.85,0],b,fork(False)),
                                    (p+np.column_stack([s*x,y-.85,0*t]),d,wrist())]:
                stock = list(parts)
                if s<0:
                    for _,m in stock:
                        m.apply_scale([1,1,-1])
                yield pos,yaw,angle,stock
        p = np.broadcast_to(np.array(site)+[0,.3,-1.12],(len(t),3))
        u = .27+.89*np.sin(phase)
        yield p,np.pi/2,u,neck()
        tip = p+np.column_stack([0*t,3.55*np.sin(u)+.24*np.cos(u),-3.55*np.cos(u)+.24*np.sin(u)])
        yield tip,0,None,catch()


def fixed():
    yield from renritsu.members()
    yield 'street',block(-49,89,-.32,0,-43,-12)
    for j,(x,y,z) in enumerate(SITES):
        for role,m in yamahoko.float_frame('beni' if j%2 else 'indigo'):
            if role=='crown':
                break
            yield role,m.apply_translation([x,0,z])
        yield 'platform',block(x-1.42,x+1.42,9.73,9.98,z-1.7,z+1.7)
        for s in (-1,1):
            q = x+s*.46
            yield 'leg',block(q-.11,q+.11,9.98,13.72,z-.11,z+.11)
            for i in range(6):
                yield oval('ivory',[x+s*(.1+i*.08),13.84,z+1.42],[.19,.24,1.26-.07*i])
            for role,m in [('stile',upright(.85)),*pin(0)]:
                yield role,m.apply_translation([x+s*.91,y,z])
            for role,m in pin(0):
                yield role,m.apply_translation([x+s*.91,y-.85,z])
            yield 'seat',block(min(q,x+s*.75),max(q,x+s*.75),13.39,13.7,z-.08,z+.08)
        yield oval('ivory',[x,13.84,z],[.66,.72,1.34])
        for role,m in [*pin(0),('ear',beam(0,.21)),('ear',beam(0,-.21))]:
            yield role,m.apply_transform(rotation_matrix(np.pi/2,[0,1,0])).apply_translation([x,14.3,z-1.12])


def members():
    yield from fixed()
    for p,yaw,a,stock in groups(np.zeros(1)):
        frame = rotation_matrix(yaw,[0,1,0])
        if a is not None:
            frame = frame@rotation_matrix(a[0],[0,0,1])
        frame[:3,3] = p[0]
        for role,m in stock:
            yield role,m.apply_transform(frame)
