"""Ōgaki Mai — imagined twin sensu dolls. Metres, Y up, facing -Z.
Each sleeve carries a travelling spindle; thirteen rigid painted leaves
slide past each other in separate planes. Choreography, not torque simulation.
"""
import numpy as np
from trimesh.transformations import rotation_matrix
from . import renritsu, yamahoko
from .nagoya_enso import beam, rod
from .hikone_kaidan import journal
from .kigumi import block
from .takayama_shishi import oval

SITES = [(18+13*i,13,-25-2*abs(i)) for i in range(-6,7)]
INKS = ('indigo','jade','beni')
REACH = 2.05


def leaf(i,r=.075):
    z = .04*i
    m = beam(0,0,r)
    v = m.vertices
    v[v[:,0]>.159,0] = 1.25
    v[:,2] = z+v[:,2]*.2
    yield 'hinoki',m
    for role,a,b in [('gold',1.25,1.36),('beni' if i%2 else 'ivory',1.36,2.38),
                     ('gold',2.38,2.48),('ink',2.48,2.54)]:
        panel = block(a,b,-.128,.128,z-.016,z+.016)
        panel.vertices[:,1] *= panel.vertices[:,0]
        yield role,panel


def sleeve(color,r=.075):
    yield color,block(0,1.72,-.32,.32,.32,.94)
    yield 'gold',block(1.72,1.81,-.33,.33,.32,.94)
    yield oval('ivory',[REACH,.0,.55],[.32,.25,.23])
    yield 'peg',rod(REACH,-.28,.32,r)
    for a in (-.34,.28):
        yield 'button',rod(REACH,a,a+.06,.134)
    for i in range(-6,6):
        z = .04*i+.02
        m = journal(z-.003,z+.003,r+.003,.124)
        m.vertices[:] = m.vertices[:,[1,2,0]]+[REACH,0,0]
        yield 'washer',m


def groups(t):
    for j,site in enumerate(SITES):
        for s in (-1,1):
            wave = np.cos(np.pi*t/5+.94*(j-6)+s*.58)
            lift = .35+.48*wave
            angle = np.pi/2+s*(lift-np.pi/2)
            shoulder = np.broadcast_to(np.array(site)+[s*.76,0,-.88],(len(t),3))
            yield shoulder,0,angle,sleeve(INKS[j%3])
            wrist = shoulder+REACH*np.column_stack([np.cos(angle),np.sin(angle),0*t])
            for i in range(-6,7):
                yield wrist,0,np.pi/2+s*(.28*wave-.75+i*(.13+.11*wave)),leaf(i)


def dancer(color):
    yield 'platform',block(-1.85,1.85,-3.27,-3.04,-1.65,1.65)
    yield oval(color,[0,-1.24,0],[1.04,1.88,.78])
    yield oval('gold',[0,-1.15,0],[1.12,.29,.8])
    yield oval('ivory',[0,.55,0],[.33,.59,.32])
    yield oval('ivory',[0,1.35,0],[.72,.86,.68])
    yield oval('ink',[0,1.84,.21],[.84,.69,.82])
    yield oval('ink',[0,2.51,.42],[.52,.38,.48])
    yield oval('beni',[0,2.28,.33],[.58,.11,.53])
    yield oval('beni',[0,.95,-.6],[.15,.05,.06])
    for s in (-1,1):
        yield oval('ink',[s*.28,1.38,-.62],[.135,.046,.07])
        yield oval('beni',[s*.36,1.17,-.55],[.108,.079,.06])
        yield oval('gold',[s*.78,1.99,-.13],[.18,.19,.19])


def fixed():
    yield from renritsu.members()
    yield 'street',block(-68,104,-.32,0,-45,-12)
    for j,site in enumerate(SITES):
        color = INKS[j%3]
        for role,m in yamahoko.float_frame(color):
            if role=='crown':
                break
            yield role,m.apply_translation([site[0],0,site[2]])
        for role,m in dancer(color):
            yield role,m.apply_translation(site)


def members():
    yield from fixed()
    for p,_,a,stock in groups(np.zeros(1)):
        frame = rotation_matrix(a[0],[0,0,1])
        frame[:3,3] = p[0]
        for role,m in stock:
            yield role,m.apply_transform(frame)
