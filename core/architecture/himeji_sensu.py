"""Himeji moon terrace — conjectural brisé screen choreography, metres Y up."""
import numpy as np
import trimesh
from . import renritsu
from .kigumi import block, wedged_bent

SITES = [(20+20*i+10*k,4+6*(1-k),-21-16*k) for k in range(2) for i in range(-2-k,3)]
LEAVES = range(-6,7)


def cheek(top,z,r):
    """Extend one side of a square bored boss into a tooth or paddle shank."""
    a = np.arange(32)*np.pi/16
    unit = np.column_stack((np.cos(a),np.sin(a)))
    rim = .32*unit/abs(unit).max(1)[:,None]
    v = np.vstack((unit*(r+.005),rim))
    faces = []
    for i in range(32):
        j = (i+1)%32
        faces.extend([(i,i+32,j),(j,i+32,j+32)])
    # Attach strip using the same nine boundary vertices, before extrusion.
    side = np.arange(36,45) if top else np.arange(52,61)
    tip = v[side].copy()
    tip[:,1] = 3 if top else -1.5
    for i,k in enumerate(side[:-1]):
        faces.extend([(k,64+i,65+i),(k,65+i,k+1)])
    m = trimesh.creation.extrude_triangulation(np.vstack((v,tip)),np.array(faces),.1)
    return m.apply_translation((0,0,z-.05))


def comb(r=.17):
    yield 'sill',block(-.45,.45,-2,-1.5,-1.75,1.75)
    for i in range(14):
        yield 'tooth',cheek(False,.24*(i-6.5),r)
    yield 'axle',trimesh.creation.cylinder(r,3.6,sections=48)
    for s in (-1,1):
        yield 'boss',trimesh.creation.annulus(r,.29,height=.16,sections=48).apply_translation((0,0,s*1.69))


def blade(i,r=.17):
    z = .24*i
    yield 'shank',cheek(True,z,r)
    for j in range(24):
        for k in range(-3,4):
            m = block(k-.5,k+.5,3+j*.25,3.25+j*.25,z-.045,z+.045)
            x,y,_ = m.vertices.T
            x *= y*np.tan(np.pi/30)/3.5
            # Full moon over two scalloped banks of mist at maximum spread.
            a = i*np.pi/15-k*np.pi/105
            u,v = (3.125+.25*j)*np.array([np.sin(a),np.cos(a)])
            if j in (0,22,23) or (abs(i)==6 and abs(k)==3):
                role = 'beni'
            elif u*u+(v-6)**2<4.6:
                role = 'moon'
            elif v<3+.54*np.cos(u*2):
                role = ('mist','aqua','foam')[int(v*4+np.sin(u))%3]
            else:
                role = 'ink' if i%2 else 'indigo'
            yield role,m


def angle(j,i,t):
    return i*np.pi/15*(.61+.39*np.cos(np.pi*t/5+(j-2)*1.2))


def moving():
    for j,p in enumerate(SITES):
        for i in LEAVES:
            mat = trimesh.transformations.rotation_matrix(angle(j,i,0),[0,0,1])
            mat[:3,3] = p
            for role,m in blade(i):
                yield role,m.apply_transform(mat)


def members():
    yield from renritsu.members()
    yield 'apron',block(-41,81,-.45,0,-46,-10)
    for x,y,z in SITES:
        for b in range(-3,4):
            for role,m in wedged_bent(2,z+b,.36,y-2.55):
                yield role,m.apply_translation((x,0,0))
            for d in (-2,2):
                yield 'ishi',block(x+d-.38,x+d+.38,0,.36,z+b-.38,z+b+.38)
        for d in (-2,2):
            yield "keta",block(x+d-.2,x+d+.2,y-2.55,y-2.3,z-3.5,z+3.5)
        for b in range(-10,10):
            yield 'board',block(x+.25*b,x+.25*(b+1),y-2.3,y-2,z-3.5,z+3.5)
        for role,m in comb():
            yield role,m.apply_translation((x,y,z))
    yield from moving()
