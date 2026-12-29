"""Chichibu Kasa: speculative two-stroke parasol floats. External hoist; Y up."""
import numpy as np
from trimesh.transformations import rotation_matrix
from .garan import gallery, place
from .sanmon import members as gate
from .woolhall import block, cut_stock
from .takayama_shishi import oval
from .yamahoko import chassis

SITES = [(10*i,-14+2*abs(i)) for i in range(-5,6)]


def mast(p=.07):
    """Closed travel slots at right angles; short upper dog stays inside outer bore."""
    if not .05 <= p <= .09:
        raise ValueError('dog radius')
    def axis(a,b):
        return [-a,-b,-p,p,b,a]
    a = axis(.55,.405)
    yield 'case',cut_stock(a,[2.18,3.5-p,6.5+p,8],a,
        lambda i,j,k: (i in (0,4) or k in (0,4)) and not(j==1 and k==2))
    b = axis(.4,.255)
    yield 'slide',cut_stock(b,[3,3.5-p,3.5+p,5-p,8+p,9],b,
        lambda i,j,k: (i in (0,4) or k in (0,4)) and not(j==1 and k==2 or j==3 and i==2))
    yield 'longdog',block(-.68,.68,3.5-p,3.5+p,-p,p)
    c = [-.25,-p,p,.25]
    yield 'staff',cut_stock(c,[4,5-p,5+p,10],[-.25,.25],lambda i,j,k: i!=1 or j!=1)
    yield 'shortdog',block(-p,p,5-p,5+p,-.4,.4)


def crown(color):
    yield 'boss',block(-.45,.45,10,10.36,-.45,.45)
    yield oval('gold',[0,10.79,0],[.41,.45,.41])
    for i in range(24):
        frame = rotation_matrix(i*np.pi/12,[0,1,0])
        # Contiguous radial gores, curved in six courses with gilded battens.
        for j in range(6):
            for rib in (False,True):
                m = block(-1,1,0,.065 if rib else .04,.45+.6*j,1.05+.6*j)
                x,y,r = m.vertices.T
                x *= .035 if rib else r*np.tan(np.pi/24)
                y += 10.25-.055*r*r-(.065 if rib else 0)
                role = 'gold' if rib else ('ivory' if i%2 else color)
                yield role,m.apply_transform(frame)
        for j in range(6):
            h = 9.35-j*.29
            m = block(-.27,.27,h-.29,h,4,4.06)
            yield (color if (j+i)%3 else 'gold'),m.apply_transform(frame)
        yield 'cord',block(-.02,.02,6.78,7.61,4,4.04).apply_transform(frame)
        yield oval('light',frame[:3,:3]@[0,6.55,4.02],[.2,.26,.2])


def moving():
    for i,(x,z) in enumerate(SITES):
        yield from place(list(mast())[1:],x,z)
        yield from place(crown(('ruby','jade','violet')[i%3]),x,z)


def members():
    yield 'night',block(-73,73,-.4,0,-24,31)
    yield from place(gate(),0,17)
    for s in (-1,1):
        yield from place(gallery(-24,24),s*44,17)
        yield from place(gallery(-16,16),s*64,-4,1 if s<0 else 3)
    for x,z in SITES:
        yield from place(chassis(),x,z)
        yield 'deck',block(x-1.65,x+1.65,2.08,2.18,z-2.8,z+2.8)
        yield from place([next(mast())],x,z)
        for s in (-1,1):
            for k in (-1,1):
                a,b = x+1.4*s,z+2.5*k
                yield 'pole',block(a-.09,a+.09,2.18,5.62,b-.09,b+.09)
                for j in range(6):
                    yield oval('light',[a,2.5+j*.55,b],[.21,.25,.21])
    yield from moving()
