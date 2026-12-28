"""Mountain image foundry. Two stages of clay investment under travelling trusses."""
import numpy as np
import trimesh
from .daibutsuden import buddha
from .garan import place
from .kigumi import block, sori, mitesaki
from .uto import bored


def shoe():
    """Sliding shoe, upright stud through chord end, horizontal draw key."""
    yield 'runner',block(-.8,.8,15,15.5,-.9,.9)
    stud = bored(-.08,.08,-.29,.08,-.2,.2,0)
    yield 'stud',stud.apply_scale([2,3,1]).apply_translation([0,16.37,0])
    socket = bored(-.15,.15,-.09,.09,15.5,16.25,0)
    x,z,y = socket.vertices.copy().T
    socket.vertices[:] = np.column_stack((4*x,y,-5*z))
    yield 'socket',socket
    yield 'key',block(-.08,.08,16.25,16.49,-.79,.79)


def bridge(load):
    for z in (-1.5,1.5):
        for x in (-21,21):
            yield from place(shoe(),x,z)
        yield 'chord',block(-20.4,20.4,15.5,16.25,z-.45,z+.45)
        yield 'chord',block(-20.4,20.4,19.45,20,z-.35,z+.35)
        for i in range(12):
            brace = block(-.24,.24,16.25,19.45,z-.24,z+.24)
            brace.vertices[:,0] += (i-5.5)*3.36+(-1)**i*(brace.vertices[:,1]-17.85)*.9
            yield 'web',brace
    for x in range(-20,21,4):
        yield 'cross',block(x-.19,x+.19,20,20.4,-2,2)
    yield 'winch',block(load-1.4,load+1.4,20.4,21,-2,2)
    for s in (-1,1):
        x = load+s*.91
        yield 'fall',block(x-.04,x+.04,13,20.4,-.04,.04)
    yield 'bail',block(load-1,load+1,12.8,13,-.12,.12)
    for i in range(6):
        y = 11+.3*i
        pot = trimesh.creation.cylinder(.69+.05*i,.3,sections=24)
        pot.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
        yield 'ladle',pot.apply_translation([load,y+.15,0])


def investment():
    # Individual triangular refractory pieces taken directly off the pattern.
    faces = [(2,1,0),(3,4,5),(0,1,4),(4,3,0),(1,2,5),(5,4,1),(2,0,3),(3,5,2)]
    for role,m in buddha():
        # Consumers translate meshes in place; retain pattern coordinates.
        yield role,m.copy()
        if role not in ('robe','bronze') or max(m.extents)<3:
            continue
        for t in m.triangles:
            if t[:,0].mean()>0:
                outer = m.bounds.mean(0)+1.09*(t-m.bounds.mean(0))
                yield 'clay',trimesh.Trimesh(np.vstack((t,outer)),faces,process=False)


def hall():
    for s in (-1,1):
        x = 21*s
        yield 'rail',block(x-.6,x+.6,14,15,-18,18)
        for z in range(-16,17,4):
            yield 'pier',block(x-.56,x+.56,0,14,z-.56,z+.56)
    for turn in range(4):
        a,b = (24,18) if turn%2==0 else (18,24)
        for x in range(-a+6*(turn%2),a+1-6*(turn%2),6):
            yield from place([('pillar',block(x-.6,x+.6,0,21,b-.6,b+.6))],0,0,turn)
            yield from place(mitesaki(x,21,b,1),0,0,turn)
            if turn==2 and abs(x)<=12:
                continue
            for j in range(15):
                u = x-2.7+j*.38
                yield from place([('renji',block(u,u+.13,4,19,b-.1,b+.1))],0,0,turn)
            for h in (3.5,19):
                yield from place([('nuki',block(x-3,x+3,h,h+.5,b-.25,b+.25))],0,0,turn)
    for z in range(-18,19,6):
        yield 'tie',block(-25,25,22.8,23.5,z-.44,z+.44)
        if abs(z)<=12:
            for x in (-18,18):
                yield 'queen',block(x-.5,x+.5,23.5,29,z-.5,z+.5)
                yield from mitesaki(x,29,z,1)
            yield 'collar',block(-19,19,30.8,31.5,z-.36,z+.36)
            t = (16-abs(z))/16
            yield 'king',block(-.4,.4,31.5,31.82+11*(.48*t+.52*t*t),z-.4,z+.4)
    for s in (-1,1):
        yield "plate",block(s*24-.4,s*24+.4,22.8,23.5,-18,18)
        yield "plate",block(s*18-.4,s*18+.4,30.8,31.5,-13,13)
    yield from sori(28,22,9,5,23.5,16)
    yield from sori(22,16,15.95,11,32,24)
    yield 'ridge',block(-7,7,43,43.9,-.48,.48)


def members(travel=9):
    if not 6<=travel<=15:
        raise ValueError('bridge outside runway')
    for i in range(5):
        yield 'ishi',block(-34+i,34-i,-10+i,-9+i,-28+i,28-i)
    for a,b in [(-30,-20),(-4,4),(20,30)]:
        yield 'ishi',block(a,b,-5,0,-24,24)
    for s in (-1,1):
        x = 12*s
        for a,b in [(-24,-9),(9,24)]:
            yield 'ishi',block(x-8,x+8,-5,0,a,b)
        for h in range(-5,0):
            for side in (-1,1):
                u = x+7.75*side
                yield 'lining',block(u-.25,u+.25,h,h+1,-9,9)
                yield 'lining',block(x-7.5,x+7.5,h,h+1,8.75*side-.25,8.75*side+.25)
        for role,m in place(investment() if s>0 else buddha(),x,0):
            yield role,m.apply_translation([0,-5,0])
        yield from place(bridge(x),0,s*travel)
    yield from hall()
