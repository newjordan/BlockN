"""Osaka Seri — imagined canal kabuki below the keep, metres Y up.
Counter-handed timber jacks rise through fixed tapped blocks. The upper
turntables have independent choreography; drives and friction not modelled.
"""
import numpy as np
import trimesh
from . import osaka, osaka_hanamichi
from .garan import place
from .kigumi import block
from .nagoya_emaki import upright
from .takayama_shishi import oval

SITES = osaka_hanamichi.SITES
PITCH = .48


def thread(hand, nut=False, depth=.046):
    """Sweep a rounded thread, leaving 9 mm radial running clearance."""
    if hand not in (-1,1) or not .03 <= depth <= .055:
        raise ValueError('thread form')
    lo,hi = (1.68,2.64) if nut else (.12,3.48)
    levels = np.linspace(lo,hi,round((hi-lo)*16/PITCH)+1)
    back = .52 if nut else 0
    profile = [(back,lo),*((.24,y) for y in levels),(back,hi)]
    if nut:
        profile = profile[::-1]+[profile[-1]]
    m = trimesh.creation.revolve(profile,sections=32)
    m.vertices[:] = m.vertices[:,[1,2,0]]
    x,y,z = m.vertices.T
    radius = np.hypot(x,z)
    mask = np.isclose(radius,.24)
    phase = 2*np.pi*y/PITCH-hand*np.arctan2(-z,x)
    scale = np.ones(len(x))
    scale[mask] = (.24+.009*nut+depth*np.cos(phase[mask]))/.24
    if nut:
        edge = ~mask
        scale[edge] = back/np.maximum(abs(x[edge]),abs(z[edge]))
    x *= scale
    z *= scale
    return m


def trestle():
    for s in (-1,1):
        x = s*1.65
        yield 'tap',thread(s,True).apply_translation([x,0,0])
        for k in (-1,1):
            z = k*.68
            yield 'post',block(x-.22,x+.22,-.6,1.68,z-.16,z+.16)
            yield 'shoe',block(x-.52,x+.52,1.68,2.64,z-.16,z+.16)
            yield 'sill',block(x-.52,x+.52,-.86,-.6,z-.55,z+.55)
    for z in (-.99,.99):
        yield 'nuki',block(-2.42,2.42,1.92,2.22,z-.15,z+.15)


def cradle():
    yield 'girder',block(-2.18,2.18,3.62,4.04,-.38,.38)
    yield 'race',upright(4.04,4.19,1.13)


def revolve():
    yield 'hub',upright(4.19,4.31,2.58)
    for j in range(-12,13):
        z = j*.202
        a = np.sqrt(2.58**2-(abs(z)+.101)**2)
        yield 'maple',block(-a,a,4.31,4.43,z-.101,z+.101)
    for i in range(13):
        a = (i-6)*.19
        x,z = 2.26*np.sin(a),2.26*np.cos(a)
        yield 'red',upright(4.43,5.68,.065).apply_translation([x,0,z])
        yield oval('lantern' if i%2 else 'ivory',[x,6,z],[.18,.32,.18])


def fixed():
    yield from osaka.members()
    yield from osaka_hanamichi.stands()
    yield 'water',block(-10,10,-1,-.86,-91,-25)
    yield 'dais',block(-22,22,0,4.43,-25,-23)
    for s in (-1,1):
        yield 'court',block(*sorted([10*s,43*s]),-.86,0,-91,-23)
        for j in range(66):
            yield 'quay',block(*sorted([9.5*s,10*s]),-.86,.26,j-91,j-90)
    for x,z in SITES:
        yield from place(trestle(),x,z)
        # Saw the two inner plank ends to a common circular clearance.
        for side in (-1,1):
            a = x+side*2.82
            for k in (-1,1):
                b = z+k*2.64
                yield 'pile',block(a-.13,a+.13,-.86,3.98,b-.13,b+.13)
            yield 'stringer',block(a-.14,a+.14,3.98,4.25,z-3,z+3)
            for i in range(36):
                b = -3+i/6
                board = block(0,3,4.25,4.43,b,b+1/6)
                u,_,v = board.vertices.T
                inside = u==0
                u[inside] = np.sqrt(np.maximum(.004,2.64**2-v[inside]**2))
                if side<0:
                    board.apply_transform(np.diag([-1,1,1,1]))
                yield 'walk',board.apply_translation([x,0,z])


def groups(t):
    for j,(x,z) in enumerate(SITES):
        h = .72*(1-np.cos(.2*np.pi*t+j*np.pi/5))
        p = np.column_stack((0*t+x,h,0*t+z))
        for s in (-1,1):
            stock = [('screw',thread(s)),('cap',upright(3.48,3.62,.37))]
            yield p+[s*1.65,0,0],s*2*np.pi*h/PITCH,0*t,stock
        yield p,None,None,cradle()
        yield p,np.sign(x)*np.pi*h/1.44,0*t,revolve()


def members():
    for item in fixed():
        yield item
    for p,yaw,_,stock in groups(np.zeros(1)):
        turn = trimesh.transformations.rotation_matrix(0 if yaw is None else yaw[0],[0,1,0])
        for role,m in stock:
            yield role,m.apply_transform(turn).apply_translation(p[0])
