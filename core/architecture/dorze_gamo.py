"""Gamo highlands — speculative Dorze-inspired assembly baskets, not replicas.
Y up, metres. Laminated split bamboo modelled as solid stock.
"""
from math import pi, tan
import numpy as np
from trimesh.transformations import rotation_matrix
from .woolhall import block, cut_stock


N = 48
STEP = 2*pi/N


def splice(width=.28):
    """Two mitred half chords meet in a lapped scarf with shouldered drop key."""
    if not .16 <= width <= .4:
        raise ValueError('insufficient cheek')
    a = width/2
    xs = [8.4,9-a,9+a,9.6]
    ys = [27,27.5,28]
    zs = [-3,-.85,-a,a,.85,3]
    for side in (0,1):
        m = cut_stock(xs,ys,zs,lambda i,j,k:
                      (k==side*4 or 0<k<4 and j==side) and not (i==1 and k==2))
        x,_,z = m.vertices.T
        ends = abs(z)==3
        z[ends] = np.sign(z[ends])*x[ends]*tan(pi/12)
        yield ('lower','upper')[side],m
    yield 'key',cut_stock([9-2*a,*xs[1:3],9+2*a],[26.7,*ys,28.22],
                          [-2*a,-a,a,2*a],lambda i,j,k: j==3 or i==k==1)


# Each profile break lands on a course boundary. Radius to centre of rib.
HEIGHT = [0,6,12,18,24,27,28,32,36,39,40]
RADII = [16,16.6,16,14.6,12.2,9,9,7.7,5.5,3,1]


def radius(y):
    return np.interp(y,HEIGHT,RADII)


def course(j,parity):
    """Flat bearing at each upright, diagonal return through the next gap."""
    y = j*.5
    m = cut_stock([-.045,.045],[y,y+.47],[0,.19,.81,1],lambda *p: True)
    x,h,z = m.vertices.T
    r = radius(h)+x+(-1)**(j+parity)*np.where(z<.5,.2,-.2)
    angle = z*STEP
    x[:] = r*np.cos(angle)
    z[:] = r*np.sin(angle)
    return m


def basket():
    for i in range(12):
        rot = rotation_matrix(-(4*i+.5)*STEP,[0,1,0])
        for role,m in splice():
            yield role,m.apply_transform(rot)
    rows = [[course(j,p) for j in range(80)] for p in range(2)]
    for i in range(N):
        rot = rotation_matrix(-i*STEP,[0,1,0])
        door = 34<=i<38
        for j,m in enumerate(rows[i%2]):
            if door and j<12 or 54<=j<56:
                continue
            motif = (j+min(i%8,7-i%8))%16
            role = ('red' if motif<2 else 'cream' if motif==2 else
                    'brown' if j%4==0 else 'straw' if (j+i)%2 else 'honey')
            yield role,m.copy().apply_transform(rot)
        for a,b in zip(HEIGHT,HEIGHT[1:]):
            if a==27 or a==0 and 34<i<38:
                continue
            m = block(-.155,.155,a,b,-.09,.09)
            m.vertices[:,2] *= np.minimum(1,radius(m.vertices[:,1])/5)
            m.vertices[:,0] += radius(m.vertices[:,1])
            yield 'rib',m.apply_transform(rot)
        if not 34<i<38:
            yield 'pad',block(15.5,16.5,-.4,0,-.42,.42).apply_transform(rot)
        for k in range(12):
            m = block(3+k,4+k,-.4,.02,0,1)
            m.vertices[:,2] *= m.vertices[:,0]*tan(STEP)
            yield 'mat',m.apply_transform(rot)
        if i%4:
            for k in (6,9,12):
                m = block(k,k+.65,.02,.68,0,1)
                m.vertices[:,2] *= m.vertices[:,0]*tan(STEP)
                yield 'bench',m.apply_transform(rot)
    # Projecting entrance snout: barrel of bowed staves with downswept lip.
    for s in (-1,1):
        for k in range(19):
            z = -23+k*.4
            yield 'jamb',block(s*4.3-.16,s*4.3+.16,-.4,3.5,z,z+.38)
    for i in range(32):
        m = block(4.14,4.46,0,1,-23,-15)
        x,y,z = m.vertices.T
        angle = (i+y)*pi/32
        y[:] = 3.5+x*np.sin(angle)*(1+(z+23)*.035)
        x[:] *= np.cos(angle)
        yield 'honey' if i%2 else 'brown',m
    yield 'lintel',block(-4.6,4.6,5.6,6,-16.8,-15.8)
    yield 'hearth',block(-2.4,2.4,-.4,.4,-2.4,2.4)


def members():
    for role,m in basket():
        yield role,m.copy()
        for x,z,s in [(-27,3,.53),(27,3,.53),(-19,-21,.44),(19,-21,.44)]:
            yield role,m.copy().apply_scale(s).apply_translation([x,0,z])
