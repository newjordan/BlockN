"""Ise Bay pearl court. Nine ama festival stages around a tidal mirror.
Invented ceremonial machinery; ideal single-layer opposed falls. Y up, m.
"""
from math import pi, sqrt
import trimesh
from .kigumi import block, wedged_bent
from .kenroku import sector
from .erzgebirge import wheel, lathe
from .woolhall import cut_stock


def drive():
    """Octagon with continuous feather shared between arbor and drum."""
    d = .8*(sqrt(2)-1)
    y = [-.8,-d,-.25,.16,.25,d,.42,.8]
    z = [-.8,-d,-.25,-.09,.09,.25,d,.8]
    drum = cut_stock([-1.4,1.4],y,z,lambda i,j,k: not (
        (2<=j<=3 and 2<=k<=4) or (j in (4,5) and k==3)))
    for v in drum.vertices:
        if abs(v[1])==abs(v[2])==.8:
            v[1:] *= (.8+d)/1.6
        elif v[1]==.42 and abs(v[2])==.8:
            v[2] *= (.8+d-.42)/.8
    # Flip the end-cell diagonal where the bevel collapsed one triangle.
    for f,area in enumerate(drum.area_faces):
        if area < 1e-10:
            i = f - f%2
            a,b,c = drum.faces[i]
            e = drum.faces[i+1,2]
            drum.faces[i:i+2] = [[a,b,e],[b,c,e]]
    yield 'drum',drum
    yield 'arbor',cut_stock([-2.3,2.3],y[2:5],z[2:6],lambda i,j,k:(j,k)!=(1,1))
    yield 'feather',block(-1.6,1.6,.16,.42,-.09,.09)


def hoist(angle):
    rot = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    for role,m in drive():
        yield role,m.apply_transform(rot)
    for s in (-1,1):
        x = s*1.85
        for role,r,w,c in [('reel',1,.7,x),('journal',.25,1.3,s*2.95)]:
            m = trimesh.creation.cylinder(radius=r,height=w,sections=64)
            m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
            yield role,m.apply_transform(rot).apply_translation([c,0,0])
        yield 'bearing',block(3.15*s-.3,3.15*s+.3,-4,-.25,-.48,.48)
        bottom = -6-s*angle
        yield 'cord',block(x-.04,x+.04,bottom+2,0,s-.04,s+.04)
        if s<0:
            yield 'weight',block(x-.42,x+.42,bottom,bottom+2,s-.42,s+.42)
        else:
            role,m = lathe('base',.87,bottom,bottom+.12,1,24)
            yield role,m.apply_translation([x,0,0])
            for j in range(24):
                a = j*pi/12
                for role,b,h,t in [('reed',.12,1.13,.84),('rim',1.25,.12,1)]:
                    m = sector(a,a+t*pi/12,bottom+b,.78,.87,h)
                    yield role,m.apply_translation([x,0,1])
            for hand in (-1,1):
                m = block(-.035,.035,1.37,2,-.035,.035)
                m.vertices[:,0] += hand*.82*(2-m.vertices[:,1])/.63
                yield 'cord',m.apply_translation([x,bottom,1])


def stage(angle):
    for role,m in hoist(angle):
        yield role,m.apply_translation([0,10,40])
    for i in range(88):
        z = 20+i*.25
        for a,b in ([(-6,6)] if z<37.5 else [(-6,-2.8),(2.8,6)]):
            yield 'board',block(a,b,5.75,6,z,z+.25)
    for s in (-1,1):
        for d in (3.15,5):
            x = s*d
            yield 'sill',block(x-.22,x+.22,5.25,5.75,20,42)
            for z in range(21,42,4):
                yield 'pile',block(x-.32,x+.32,-1,5.25,z-.32,z+.32)
                yield 'ishi',block(x-.58,x+.58,-1.5,-1,z-.58,z+.58)
        yield 'rail',block(s*5.8-.1,s*5.8+.1,7.2,7.4,20,42)
        for j in range(55):
            z = 20+.4*j
            yield 'pale',block(s*5.8-.06,s*5.8+.06,6,7.2,z,z+.13)
    for z in range(21,42,4):
        yield from wedged_bent(5,z,6,14)
        yield 'king',block(-.19,.19,13.71,18.5,z-.18,z+.18)
    yield 'ridge',block(-.2,.2,18.5,19,20,44)
    for s in (-1,1):
        yield 'plate',block(s*5-.24,s*5+.24,14,15.05,20,44)
    # Concave gables; longitudinal eave tips turn up over the water.
    for j in range(60):
        z = 20+.4*j
        for i in range(-16,16):
            a = .44*i
            for role,w,b,h in [('kawara',.44,0,.15),('rafter',.14,-.25,0)]:
                if role=='rafter' and j%2: continue
                m = block(a,a+w,b,h,z,z+.4)
                x,y,t = m.vertices.T
                y += 14.75+4.5*(1-abs(x)/7.04)**1.8+1.45*((t-32)/12)**8
                yield role,m
    for i in range(12):
        a = (i-6)*pi/54
        for j in range(20):
            r = 14+.3*j
            yield 'board',sector(a,a+pi/54,5.75,r,r+.3,.25)
        yield 'sill',sector(a,a+pi/54,5.25,14,20,.5)
        yield 'rail',sector(a,a+pi/54,7.2,14,14.2,.2)
        yield 'pale',sector(a,a+.012,6,14,14.2,1.2)
        if i%3==0:
            yield 'pile',sector(a,a+.034,-1.5,15,15.6,6.75)


def members(angle=1.25):
    if not -2<=angle<=2:
        raise ValueError('fall outside festival stroke')
    yield lathe('sea',51,-1.5,0,n=108)
    yield from wheel(stage(angle),9)
    for i in range(9):
        yield lathe('gold' if i%2 else 'nuki',7-.48*i,1.2*i,1.2*(i+1),n=36)
    yield 'pearl',trimesh.creation.icosphere(subdivisions=3,radius=4).apply_translation([0,14.8,0])
