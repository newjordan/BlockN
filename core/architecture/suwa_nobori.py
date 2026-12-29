"""Suwa Nobori — imagined Onbashira court. Driven plumb standards; metres Y up."""
import numpy as np
import trimesh
from .yomeimon import members as shrine
from .woolhall import block, cut_stock
from .bonsho import rod
from .mino import sleeve

SITES = [(s*11,-26-8*j) for j in range(4) for s in (-1,1)]
TIP = np.array([0.,26.,-1.55])


def angle(i,t):
    return -np.sign(SITES[i][0])*.56*(1+np.cos(np.pi*t/4+i//2*np.pi/2+.34))


def split(r=.51):
    """Two removable half shells around a square-driven journal along Z."""
    for side in (-1,1):
        a = np.linspace(0,np.pi,25)*side
        unit = np.column_stack([np.cos(a),np.sin(a)])
        outer = unit/abs(unit).max(1)[:,None]
        faces = [(i,i+25,i+26) for i in range(24)]+[(i,i+26,i+1) for i in range(24)]
        if side<0:
            faces = [f[::-1] for f in faces]
        m = trimesh.creation.extrude_triangulation(np.vstack([unit*r,outer]),np.array(faces),.8)
        yield ('lid' if side>0 else 'seat'),m.apply_translation([0,0,-.4])
    m = sleeve(.84,.26,r-.005,True)
    m.vertices[:] = m.vertices[:,[1,2,0]]
    yield 'journal',m


def drive():
    yield 'heel',cut_stock([-.84,-.26,.26,.84],[-1,-.26,.26,2],[-.84,.84],
                           lambda i,j,k:i!=1 or j!=1)
    yield 'arbor',block(-.26,.26,-.26,.26,-2.15,2.15)
    for s in (-1,1):
        role,m = list(split())[-1]
        yield role,m.apply_translation([0,0,s*1.45])
    yield 'fir',rod([0,2,0],[0,25,0],.82)
    yield 'head',block(-.82,.82,25,27,-.82,.82)
    yield 'pivot',rod([0,26,-1.95],[0,26,-.82],.14)
    yield 'gold',rod([0,27,0],[0,27.25,0],.82)
    for h in (2.2,12,24):
        for j in range(6):
            ring = trimesh.creation.annulus(.82,.94,height=.15,sections=32)
            ring.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
            yield 'straw',ring.apply_translation([0,h+.15*j,0])


def banner(i):
    yield 'eye',trimesh.creation.annulus(.145,.32,height=.5,sections=32)
    yield 'batten',block(-2,2,-.48,-.32,-.09,.09)
    for j in range(36):
        for k in range(14):
            x,y = (k-7)*.25,-.48-j*.25
            diamond = abs(2*k-13)+abs(2*(j%12)-11)
            role = 'gold' if diamond<5 else 'silk' if diamond in (10,12) else ('lake','sun')[i%2]
            yield role,block(x,x+.25,y-.25,y,-.02,.02)
    yield 'hem',block(-1.8,1.8,-9.56,-9.48,-.045,.045)


def base(i):
    x,z = SITES[i]
    return np.array([x,-1.8,z])


def moving():
    for i in range(len(SITES)):
        for r,m in drive():
            yield r,m.apply_translation(base(i))
        for r,m in banner(i):
            yield r,m.apply_translation(base(i)+TIP)


def members():
    yield from shrine()
    yield 'earth',block(-40,40,-6,-5.1,-55,-20)
    for j in range(320):
        x = j*.25-40
        yield 'deck',block(x,x+.25,-5.1,-4.8,-55,-20)
    for i,(x,z) in enumerate(SITES):
        yield 'plinth',block(x-2,x+2,-4.8,-4.45,z-2.4,z+2.4)
        for s in (-1,1):
            p = base(i)+[0,0,s*1.45]
            yield 'stool',block(-1,1,-2.65,-1,-.4,.4).apply_translation(p)
            for r,m in list(split())[:2]:
                yield r,m.apply_translation(p)
    yield from moving()
