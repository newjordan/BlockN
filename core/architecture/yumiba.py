"""Yumiba: hundred-metre cliff range with four-face revolving mato. Y up."""
from math import pi
import trimesh
from .kigumi import block, sori, wedged_bent, tokyo
from .renritsu import main_keep, placed
from .uto import bored


def turn(angle):
    return trimesh.transformations.rotation_matrix(angle,[0,1,0])


def rotor():
    # Square arbor, two socketed end boards, transverse cotter above the lid.
    yield 'arbor',arbor()
    yield 'cotter',block(-.75,.75,1.4,1.48,-.04,.04)
    yield 'shoulder',collar()
    for s in (-1,1):
        lid = bored(-.3,.3,-.3,.3,-.1,.1,0).apply_scale([4,4,1])
        lid.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
        yield 'lid',lid.apply_translation([0,1.3*s,0])
        pin = trimesh.creation.cylinder(.15,.4,sections=32)
        pin.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
        yield 'pivot',pin.apply_translation([0,2*s,0])
    for i in range(4):
        for j in range(12):
            y = -1.2+.2*j
            plank = block(-1.2,1.2,y,y+.2,1.06,1.2)
            plank.vertices[:,0] *= plank.vertices[:,2]/1.2
            yield 'stave',plank.apply_transform(turn(i*pi/2))
        # Alternating concentric bands; successively smaller faces.
        for j in range(5):
            r = (.18-.02*i)
            band = (trimesh.creation.annulus(j*r,(j+1)*r,.04,sections=48) if j else
                    trimesh.creation.cylinder(r,.04,sections=48))
            band.apply_translation([0,0,1.22])
            yield ('bull','paper','ink','paper','ink')[j],band.apply_transform(turn(i*pi/2))


def collar():
    m = bored(-.085,.085,-.085,.085,-.075,.075,0).apply_scale([4,4,1])
    m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    return m.apply_translation([0,-1.475,0])


def arbor():
    m = bored(-1.8,1.8,-.16,.16,-.16,.16,1.44)
    m.vertices[:] = m.vertices[:,[2,0,1]]
    return m


def target(index):
    for role,m in rotor():
        yield role,m.apply_transform(turn(-index*pi/2))
    for s in (-1,1):
        ring = trimesh.creation.annulus(.155,.38,.4,sections=32)
        ring.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
        yield 'socket',ring.apply_translation([0,s*2,0])
        y = 2.35*s
        yield 'yoke',block(-2.5,2.5,y-.15,y+.15,-.4,.4)


def gallery():
    for i in range(21):
        x = i*5-50
        for z in (-4,0,4,-32):
            yield 'soseki',block(x-.6,x+.6,0,.5,z-.6,z+.6)
            yield 'pier',block(x-.36,x+.36,.5,10.3,z-.36,z+.36)
        for a,b in [(-5,5),(-34,-30)]:
            yield 'beam',block(x-.32,x+.32,10.3,10.56,a,b)
        yield from placed(wedged_bent(4,0,11,17),x,0,True)
        for s in (-1,1):
            yield from tokyo(x,17,4*s,s)
        yield 'standard',block(x-.21,x+.21,11.3,15.7,-32.3,-31.7)
        if i==20:
            continue
        for j in range(20):
            u = x+j*.25
            yield 'board',block(u,u+.25,10.8,11,-5,5)
            yield 'board',block(u,u+.25,10.8,11,-34,-30)
        for z in (-4,0,4,-32):
            yield 'girt',block(x+.36,x+4.64,5,5.4,z-.2,z+.2)
            for s in (-1,1):
                brace = block(x+.36,x+4.64,0,.36,z-.18,z+.18)
                brace.vertices[:,1] += 7.6+s*(brace.vertices[:,0]-x-2.5)
                yield 'brace',brace.apply_translation([0,0,s*.18])
        for role,m in target(i%4):
            yield role,m.apply_translation([x+2.5,13.5,-32])
    for s in (-1,1):
        yield 'keta',block(-50.3,50.3,17.64,18,4.32*s-.2,4.32*s+.2)
        yield 'bridge',block(51*s-1,51*s+1,10.8,11,-2,2)
    for j in range(20):
        z = -4.875+j*.75 if j<14 else -33.8+(j-14)*.72
        yield 'joist',block(-50,50,10.56,10.8,z-.09,z+.09)
    for x in range(-45,46,5):
        yield "tie",block(x-.16,x+.16,17.64,18,-4.12,4.12)
        yield "king",block(x-.16,x+.16,18,21.82,-.14,.14)
        for s in (-1,1):
            yield "queen",block(x-.12,x+.12,18,19.48,s*2.5-.12,s*2.5+.12)
    yield from sori(51,6,5.95,4,18,8)
    yield 'ridge',block(-45.5,45.5,22,22.48,-.24,.24)


def members():
    for i in range(10):
        yield 'ishi',block(-85+i,85-i,i-10,i-9,-46+i,28-i)
    for s in (-1,1):
        for role,m in main_keep():
            if s>0:
                m.apply_transform(turn(pi))
            yield role,m.apply_translation([62*s,0,0])
    yield from gallery()
