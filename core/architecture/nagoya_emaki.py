"""Nagoya Emaki — conjectural castle festival scroll stages, Y up in metres.
A segmented endless picture winds round two square-drive hinoki drums.
Prescribed motion; the backing tapes and power train are omitted.
"""
import numpy as np
import trimesh
from . import renritsu, yamahoko
from .kigumi import block

SITES = [(18+11*j,10,-25-.22*j*j) for j in range(-6,7)]
STEP = np.pi/12
R = .8
H = 12*STEP*R


def upright(a,b,r):
    m = trimesh.creation.cylinder(radius=r,height=b-a,sections=24)
    m.vertices[:] = m.vertices[:,[1,2,0]]+[0,(a+b)/2,0]
    return m


def drum(w=.21):
    """Square sleeve around a stationary round post. Two 24-pocket wheels."""
    for role,a,b,inner,outer in [('sleeve',0,4,.126,w),('cog',.12,.34,w,.74),
                                 ('cog',3.66,3.88,w,.74),('barrel',.34,3.66,w,.766)]:
        m = trimesh.creation.annulus(r_min=inner,r_max=outer,height=b-a,sections=192)
        m.vertices[:] = m.vertices[:,[1,2,0]]+[0,(a+b)/2,0]
        x,_,z = m.vertices.T
        radius = np.hypot(x,z)
        square = np.isclose(radius,w)
        scale = w/np.maximum(abs(x[square]),abs(z[square]))
        x[square] *= scale
        z[square] *= scale
        if role=='cog':
            # Narrow tips give the rack pins clearance as they leave the arc.
            phase = np.rint(np.arctan2(x,-z)*8/STEP)%8
            tooth = ~square & (phase>=3)&(phase<=5)
            x[tooth] *= .854/outer
            z[tooth] *= .854/outer
        yield role,m


def strip(i):
    # Three snow peaks and rising suns, assembled from coloured inlay strips.
    d = i%24-12
    peak = 3.24-.181*abs(d)
    spans = [('indigo',.4,.78),('jade',.78,peak-.27),('ivory',peak-.27,peak)]
    if abs(d-6)<=2:
        dy = .21*np.sqrt(6.25-(d-6)**2)
        spans.extend([('silk',peak,2.94-dy),('beni',2.94-dy,2.94+dy),('silk',2.94+dy,3.6)])
    else:
        spans.append(('silk',peak,3.6))
    yield 'slat',block(-.099,.099,.4,3.6,-.022,.022)
    for role,a,b in spans:
        if a<b:
            yield role,block(-.099,.099,max(a,.78) if role=='ivory' else a,b,-.038,-.022)
    for a,b in [(.06,.4),(3.6,3.94)]:
        yield 'peg',upright(a,b,.021)
    for a in (.4,3.53):
        yield 'gold',block(-.099,.099,a,a+.07,-.046,-.038)


def fixed():
    yield from renritsu.members()
    yield 'street',block(-56,92,-.32,0,-39,-12)
    for j,(x,y,z) in enumerate(SITES):
        for role,m in yamahoko.float_frame(('jade','beni','indigo')[j%3]):
            if role=='crown':
                break
            yield role,m.apply_translation([x,0,z])
        for h in (9.73,14):
            yield 'platform',block(x-3.82,x+3.82,h,h+.27,z-1.24,z+1.24)
        for s in (-1,1):
            yield 'axle',upright(y,y+4,.12).apply_translation([x+s*H,0,z])
            u = x+s*3.58
            yield 'beni',block(u-.1,u+.1,10,14,z-.1,z+.1)
            for k in range(int(s==1),17):
                a = x+s*k*.24
                h = 14.27+.002*k*k
                yield 'taruki',block(a-.055,a+.055,14.27,h+.16,z-1.58,z+1.58)
                yield 'kawara',block(a-.12,a+.12,h+.16,h+.29,z-1.64,z+1.64)


def path(u):
    """Pitch coordinate to position and continuous yaw, including both returns."""
    v = u%36
    turn = np.floor(u/36)
    a = STEP*np.maximum(v-24,0)
    sign = (-1.)**turn
    return (sign*(-H+R*(STEP*np.minimum(v,24)+np.sin(a))), -sign*R*np.cos(a), -np.pi*turn-a)


def groups(t):
    for j,site in enumerate(SITES):
        advance = 18*np.sin(.2*np.pi*t+j*np.pi/3)
        for s in (-1,1):
            yield site+np.column_stack([0*t+s*H,0*t,0*t]),-STEP*advance,0*t,drum()
        for i in range(72):
            x,z,yaw = path(i+advance)
            yield site+np.column_stack([x,0*t,z]),yaw,0*t,strip(i)


def members():
    for item in fixed():
        yield item
    for p,yaw,_,stock in groups(np.zeros(1)):
        turn = trimesh.transformations.rotation_matrix(yaw[0],[0,1,0])
        for role,m in stock:
            yield role,m.apply_transform(turn).apply_translation(p[0])
