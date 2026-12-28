"""Twin Ise-inspired renewal courts. X runs along the ridge; entry from -Z."""
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .kigumi import block
from .sumiyoshi import fork


def ridge_frame():
    # Flared ridge drops vertically into matching splayed chairs beyond both gables.
    for x in (-10,10):
        yield 'ishi',block(x-1,x+1,0,.4,-1,1)
        post = extrude_profile([(-.6,.4),(.6,.4),(.6,13),(1,14),(1,14.6),
                                (.4,14.6),(.28,14),(-.28,14),(-.4,14.6),
                                (-1,14.6),(-1,14),(-.6,13)],1)
        post.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
        yield 'fork',post.apply_translation([x,0,0])
    beam = block(-12,12,14,15.01724137931,-.28,.28)
    beam.vertices[:,2] *= 1+(beam.vertices[:,1]-14)*.2/.28
    yield 'mune',beam


def roof():
    for i in range(60):
        x = (i-29.5)*.4
        for s in (-1,1):
            r = block(x-.1,x+.1,15.4,15.8,*sorted((0,s*8)))
            r.vertices[:,1] -= .8*abs(r.vertices[:,2])
            yield 'taruki',r
            for j in range(24):
                z = sorted((s*j/3,s*(j+1)/3))
                m = block(x-.2,x+.2,15.8,16.7,*z)
                m.vertices[:,1] -= .8*abs(m.vertices[:,2])
                yield ('reed','straw','reed','rush')[i%4],m
    for s in (-1,1):
        packing = extrude_profile([(0,16.7),(s*.6,16.22),(s*.6,16.7)],24)
        yield "rush",packing.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
    yield 'cap',block(-12,12,16.7,17.2,-.6,.6)
    for x in range(-9,10,2):
        for a,b in [(-2,-1.7),(-1.7,1.7),(1.7,2)]:
            yield 'billet' if b-a>1 else 'gold',trimesh.creation.cylinder(
                radius=.36,segment=[[x,17.56,a],[x,17.56,b]],sections=16)
    for s in (-1,1):
        for role,m in fork(s*12.24):
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
            yield role,m.apply_translation([0,3.2,0])


def sanctuary():
    yield from ridge_frame()
    for x in range(-8,9,4):
        yield 'summer',block(x-.3,x+.3,2.2,2.8,-6,6)
        for z in (-5,0,5):
            yield 'ishi',block(x-.65,x+.65,0,.4,z-.65,z+.65)
            yield 'leg',block(x-.4,x+.4,.4,2.2,z-.4,z+.4)
        yield 'tie',block(x-.25,x+.25,10.8,11.4,-5.5,5.5)
        yield 'king',block(x-.24,x+.24,11.4,14,-.24,.24)
        for s in (-1,1):
            z = s*5
            yield 'column',block(x-.32,x+.32,3,10.8,z-.32,z+.32)
            yield 'strut',block(x-.2,x+.2,11.4,12.8,z/2-.2,z/2+.2)
    for i in range(48):
        z = -6+i*.25
        yield 'board',block(-9,9,2.8,3,z,z+.25)
    for i in range(15):
        yield 'tread',block(-2,2,0,(i+1)/5,-12+i*.4,-11.6+i*.4)
    for s in (-1,1):
        z = s*5
        yield 'keta',block(-12,12,12.8,13.2,z/2-.25,z/2+.25)
        for i in range(80):
            x = -8+i*.2
            if s>0 or abs(x+.1)>2:
                yield 'panel',block(x,x+.2,3,10.8,z-.12,z+.12)
        for y in (8.5,10.3):
            yield 'lintel',block(-8.6,8.6,y,y+.45,z-.22,z+.22)
        for i in range(50):
            z = -5+i*.2
            yield 'gable',block(s*8-.12,s*8+.12,3,15.4-.8*max(abs(z),abs(z+.2)),z,z+.2)
    for j in range(4):
        yield 'dais',block(-3+j*.2,3-j*.2,3+j*.3,3.3+j*.3,1+j*.2,4-j*.2)
    yield from roof()


def granary():
    for x in (-3,0,3):
        for z in (-2,2):
            yield 'leg',block(x-.25,x+.25,0,2.5,z-.25,z+.25)
            yield 'guard',trimesh.creation.cylinder(radius=.78,segment=[[x,2.5,z],[x,2.68,z]],sections=24)
        yield 'summer',block(x-.25,x+.25,2.68,3,-2.7,2.7)
    for j in range(26):
        yield 'board',block(-3.6,3.6,3,3.2,-2.6+j*.2,-2.4+j*.2)
    for s in (-1,1):
        for i in range(22):
            h = 3.2+i*.2
            yield 'panel',block(-3.3,3.3,h,h+.2,s*2-.14,s*2+.14)
            yield 'gable',block(s*3-.14,s*3+.14,h,h+.2,-2.3,2.3)
        for i in range(10):
            z = s*(i+.5)*.2
            h = 9.6-abs(z)
            yield 'gable',block(s*3-.14,s*3+.14,7.6,h+.1,z-.1,z+.1)
        for i in range(40):
            x = -4+i*.2
            m = block(x,x+.2,9.6,10.1,*sorted((0,s*3)))
            m.vertices[:,1] -= abs(m.vertices[:,2])
            yield 'rush' if i%3 else 'reed',m
    yield 'cap',block(-4,4,10.1,10.4,-.3,.3)


def enclosure(w,d,h):
    for s in (-1,1):
        for side in (True,False):
            span,c = (d,s*w) if side else (w,s*d)
            for i in range(-span*5,span*5):
                u = (i+.5)/5
                if not side and s<0 and abs(u)<3:
                    continue
                a,b = (c,u) if side else (u,c)
                yield 'pale',block(a-.085,a+.085,0,h,b-.085,b+.085)
            for lo,hi in ([(-w,-3),(3,w)] if not side and s<0 else [(-span,span)]):
                for y in (.45,h-.55,h):
                    x,z = ((c-.14,c+.14),(lo,hi)) if side else ((lo,hi),(c-.14,c+.14))
                    yield 'rail',block(*x,y,y+.18,*z)
        x = s*3.4
        yield 'column',block(x-.4,x+.4,0,6,-d-.4,-d+.4)
        yield 'gold',block(x-.42,x+.42,5.7,6,-d-.42,-d+.42)
    for y,wid in ((4.5,4.3),(6,5.5)):
        yield 'lintel',block(-wid,wid,y,y+.5,-d-.45,-d+.45)
    yield 'cap',block(-5.7,5.7,6.5,6.8,-d-.58,-d+.58)


def members():
    for center in (-27,27):
        for stream in (sanctuary(),enclosure(24,24,2),enclosure(21,21,2.5),enclosure(16,14,3)):
            for role,m in stream:
                yield role,m.apply_translation([center,0,0])
        for x in (-11,11):
            for role,m in granary():
                yield role,m.apply_translation([center+x,0,-17.5])
