"""Awa Odori parade palace. Invented brisé screens, metres, Y up."""
import numpy as np
import trimesh
from .garan import place
from .hakama_shoro import rod
from .kigumi import block, sori, wedged_bent, tokyo


def eye(depth, height, width):
    # Piecewise linear outer contour; retain the concentric 32-sided bore.
    m = trimesh.creation.annulus(.105,1,height=depth,sections=32)
    x,y,z = m.vertices.T
    outer = np.hypot(x,y)>.5
    r = np.maximum(abs(x),abs(y))
    x[outer] /= r[outer]
    y[outer] /= r[outer]
    top = outer & np.isclose(y,1)
    x[outer] *= .18
    y[outer] *= .18
    x[top] *= width/.18
    y[top] = height
    return m


def screen(step):
    """Each slack cord folds outward on the bisector, keeping both legs taut."""
    if not 0<=step<=.19:
        raise ValueError('outside fan travel')
    yield 'pivot',trimesh.creation.cylinder(.1,1.6,sections=32)
    for s in (-1,1):
        cheek = eye(.2,.65,.18)
        yield 'cheek',cheek.apply_transform(np.diag([1,-1,-1,1])).apply_translation([0,0,s*.62])
        yield 'boss',trimesh.creation.cylinder(.19,.08,sections=32).apply_translation([0,0,s*.76])
    for i in range(-6,7):
        angle = i*step
        tip = np.array([-3*np.sin(angle),3*np.cos(angle),.08*i])
        leaf = eye(.068,3,.31)
        leaf.apply_transform(trimesh.transformations.rotation_matrix(angle,[0,0,1]))
        yield ('indigo','sun','red')[i%3],leaf.apply_translation([0,0,tip[2]])
        if i>-6:
            mid = (last+tip)/2
            reach = np.sqrt(.31**2-np.sum((tip-last)**2)/4)
            mid[:2] += reach*mid[:2]/np.linalg.norm(mid[:2])
            yield 'silk',rod(last,mid,.015)
            yield 'silk',rod(mid,tip,.015)
        last = tip


def gallery(head):
    yield 'ishi',block(-12,12,-.7,0,-8,8)
    for i in range(12):
        z,h = -6+i,.4*(i+1)
        for x in range(-12,12,2):
            yield 'board',block(x,x+2,h-.12,h,z,z+1)
            yield 'riser',block(x,x+2,0,h-.12,z,z+.12)
            if x%8!=2:
                for u in (x+.25,x+1.75):
                    yield 'foot',block(u-.07,u+.07,h,h+.35,z+.48,z+.83)
                yield 'bench',block(x,x+2,h+.35,h+.45,z+.4,z+.9)
    for x in range(-12,13,2):
        yield from place(wedged_bent(7,0,0,head),x,0,1)
        for s in (-1,1):
            yield from tokyo(x,head,s*7,s)
            yield "fly",block(x-.12,x+.12,head+.46,head+.55,*sorted((s*7.84,s*8.9)))
    for s in (-1,1):
        yield 'red',block(-12.4,12.4,head+.64,head+.94,s*7.32-.2,s*7.32+.2)
    # Pivot saddles sit on paired continuous rails in front of the post line.
    for z in (-5.62,-4.38):
        yield 'rail',block(-12,12,head-5.15,head-4.65,z-.14,z+.14)
        for x in (-12,-4,4,12):
            yield 'hanger',block(x-.12,x+.12,head-4.65,head-.65,z-.12,z+.12)
    for x in (-8,0,8):
        for role,m in screen(.19 if not x else .15):
            yield role,m.apply_translation([x,head-4,-5])
    for role,m in sori(13.5,9,8.5,4,head+.94,14):
        if role=='fascia' and abs(m.vertices[:,2].mean())>8.5:
            shoe = m.copy()
            y = shoe.vertices[:,1].reshape(2,2,2)
            y[:,1,:] = y[:,0,:]
            y[:,0,:] = head+.63
            yield 'shoe',shoe
        yield role,m
    for s in (-1,1):
        yield 'plate',block(-13.5,13.5,head+.55,head+.63,*sorted((s*8.3,s*9)))
    yield 'ridge',block(-5,5,head+4.94,head+5.52,-.5,.5)


def members():
    yield 'court',block(-45,45,-1,-.7,-28,28)
    for x in range(-90,90):
        yield 'stage',block(x/2,(x+1)/2,-.7,0,-9,9)
    for s in (-1,1):
        for x in (-28,0,28):
            yield from place(gallery(12 if x else 16),x,s*17,0 if s>0 else 2)
