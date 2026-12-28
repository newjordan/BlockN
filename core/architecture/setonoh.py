"""Seto Inland Sea Noh fan. Fixed piles, paired levelling wedges; metres Y up."""
import numpy as np
import trimesh
from .kigumi import block, solid, _U, _V, _W
from .nohgaku import stage, bridge
from .woolhall import cut_stock


def seat(lift=0):
    """Opposed pairs slide around the standing tongue. 1:5 bed slopes."""
    if abs(lift) > .04:
        raise ValueError('outside full bearing')
    yield 'head',cut_stock([-.36,-.13,.13,.36],[1.2,1.6,2.19],[-.32,-.1,.1,.32],
                           lambda i,j,k: not j or i==k==1)
    yield 'sleeper',cut_stock([-1.44,-.13,.13,1.44],[1.8+lift,2.3+lift],[-.32,-.1,.1,.32],
                              lambda i,j,k: i!=1 or k!=1)
    for s in (-1,1):
        z = .21*s-.11+.22*_W
        for upper in (False,True):
            # Extra tail stock allows travel without losing shoulder coverage.
            x = .96*_U-.48
            h = .1+.2*s*x
            y = 1.6+(h+(.2-h)*_V+lift if upper else h*_V)
            yield ('crown' if upper else 'sole'),solid(np.column_stack((
                x+s*lift*(2.5 if upper else -2.5),y,z)))


def platform():
    for j in range(8):
        z = -6+2.4*j
        for i in range(5):
            x = (i-2)*2.88
            yield 'pile',block(x-.31,x+.31,-4,1.2,z-.31,z+.31)
            for role,m in seat():
                yield role,m.apply_translation([x,0,z])
        for x in (-4.32,-1.44,1.44,4.32):
            yield 'rack',block(x-.64,x+.64,.34,.5,z-.27,z+1.28)
            for s in (-1,1):
                a,b = sorted((x+.64*s,x+1.13*s))
                yield 'cleat',block(a,b,.34,.5,z-.25,z+.25)
            # Open ceramic resonators below the stamping boards.
            jar = trimesh.creation.revolve([[0,.5],[.25,.5],[.53,.91],[.49,1.44],
                [.24,1.76],[.24,1.94],[.19,1.94],[.19,1.74],[.44,1.41],[.48,.93],[.22,.56],[0,.56]],sections=18)
            yield 'jar',jar.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0])).apply_translation([x,0,z+.96])
    for i in range(48):
        yield 'board',block(i*.3-7.2,i*.3-6.9,2.3,2.5,-7.2,12)
    for role,m in stage():
        if role not in ('shoe','pier','bearer','board','tread'):
            yield role,m.apply_scale(2)
    for role,m in bridge():
        if role=='foot':
            m.vertices[m.vertices[:,1]==0,1] = -2
        x,y,z = m.vertices.T.copy()
        m.vertices[:] = 2*np.column_stack((-3.6-z,y,4.8+x+z/3))
        yield role,m


def fan():
    """Thirty-six contiguous sectors. Each third bay carries a stair aisle."""
    def sector(a,b,r,d,y,h,pitch=0):
        theta = (a+(b-a)*_U)*np.pi/36
        radius = r+d*_W
        return solid(np.column_stack((-radius*np.sin(theta),y+h*_V+pitch*d*_W,-radius*np.cos(theta))))
    for i in range(-18,18):
        for j in range(16):
            r,y = 13+j,1.5+.32*j
            yield 'tier',sector(i,i+1,r,1,y-.16,.16)
            for k in range(2):
                a = i+.5*k
                if i%3==1 and not k:
                    yield 'step',sector(a,a+.5,r+.5,.5,y,.16)
                else:
                    for n in range(6):
                        yield 'mat',sector(a+.03,a+.47,r+.08+.14*n,.135,y,.055)
            yield 'joist',sector(i+.42,i+.58,r,1,y-.46,.30)
            yield 'pile',sector(i+.43,i+.57,r+.34,.32,-4,y+3.54)
        for r in (13.5,28.5):
            y = 1.5+.32*(r-13.5)
            yield 'column',sector(i+.41,i+.59,r-.18,.36,y,7)
        yield 'raker',sector(i+.39,i+.61,11,20,7.7,.35,.32)
        for j in range(40):
            r = 11+.5*j
            yield 'purlin',sector(i,i+1,r,.18,8.05+.16*j,.18,.32)
            for k in range(8):
                yield 'kawara',sector(i+k/8,i+(k+1)/8,r,.5,8.23+.16*j,.13,.32)


def members():
    yield from platform()
    yield from fan()
    yield 'water',block(-47,34,-1.4,-1.3,-33,27)
