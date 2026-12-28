"""Tsugaru winter festival palace: three demountable lantern tunnels (Y up, m)."""
from math import pi, tan, hypot, sin, cos
import trimesh
from trimesh.transformations import rotation_matrix
from .kigumi import block, wedged_bent


def lamella(r, sign):
    """Radial end cuts but a parallel-sided square bore through the crown."""
    vertices, faces = [], []
    for h in (0,.18):
        y = h + (.18 if sign<0 else 0)
        corners = [(-1,-1),(0,-1),(1,-1),(1,1),(0,1),(-1,1)]
        vertices.extend((x*(1+y/r),y,.8*sign*x+.2*z) for x,z in corners)
        vertices.extend((x*.05,y,z*.05) for x,z in corners)
    for i in range(6):
        j = (i+1)%6
        for a,b,c,d in [(i,j,j+6,i+6),(i+12,i+18,j+18,j+12),
                        (i,i+12,j+12,j),(i+6,j+6,j+18,i+18)]:
            # Fan from the outer midpoint on each long edge of the face.
            if (i in (0,3) and a==i and b==j) or (i in (0,3) and a==i+12) or (i in (3,4) and a==i and b==i+12):
                faces.extend([(a,b,d),(b,c,d)])
            else:
                faces.extend([(a,b,c),(a,c,d)])
    return trimesh.Trimesh(vertices,faces,process=False)


def crossing(r):
    yield 'rising',lamella(r,1)
    yield 'falling',lamella(r,-1)
    yield 'peg',block(-.05,.05,-.08,.42,-.05,.05)


def radial(r,x,X,a,b,z,Z):
    m = block(x,X,a,b,z,Z)
    m.vertices[:,0] *= 1+m.vertices[:,1]/r
    return m


def vault(n):
    r = 1/tan(pi/(2*n))
    stock = list(crossing(r))
    for i in range(-(n//2),n//2+1):
        turn = rotation_matrix(i*pi/n,[0,0,1])
        def place(m,z=0):
            return m.apply_translation([0,r,z]).apply_transform(turn)
        for j in range(-15,16):
            for role,m in stock:
                yield role,place(m.copy(),1.6*j)
            for k in range(4):
                z = 1.6*j-.8+.4*k
                d = abs(4*j+k-1.5)%16
                color = ('snow' if d<2 else 'indigo' if d<3 else
                         'flame' if abs(i)%4+d%8<6 else 'amber')
                yield color,place(radial(r,-1,1,.48,.52,z,z+.4))
        for s in (-1,1):
            yield 'batten',place(radial(r,.75*s-.06,.75*s+.06,.36,.48,-25,25))
            yield 'rim',place(radial(r,-1,1,-.32,.52,25.14*s-.14,25.14*s+.14))
        for j in range(-4,5):
            yield 'arch',place(radial(r,-1,1,-.32,0,4.8*j+.26,4.8*j+.54))


def hall(n,h):
    radius = hypot(1,1/tan(pi/(2*n)))
    for role,m in vault(n):
        yield role,m.apply_translation([0,h,0])
    for s in (-1,1):
        x = s*radius
        yield 'keta',block(x-.65,x+.65,h-.55,h,-25.4,25.4)
        for j in range(-50,51):
            z = j*.5
            yield 'renji',block(x+s*.52-.04,x+s*.52+.04,1,h-.55,z-.04,z+.04)
        for j in range(1,int(h)-1):
            yield 'rail',block(x+s*.60-.04,x+s*.60+.04,j,j+.08,-25,25)
    for z in [-25,25]+[4.8*j for j in range(-4,5)]:
        yield from wedged_bent(radius,z,.5,h-.55)
        for x in (-radius,radius):
            yield 'ishi',block(x-.55,x+.55,0,.5,z-.55,z+.55)
    for j in range(-24,25):
        yield "joist",block(-radius+.55,radius-.55,0,.31,j-.09,j+.09)
    for j in range(-125,125):
        yield 'board',block(-radius+.55,radius-.55,.31,.5,.2*j,.2*(j+1))
    # End fans: vertical kumiko hung from the arch inside the open portal.
    for s in (-1,1):
        for j in range(-int(radius*4)+2,int(radius*4)-1):
            x = j*.25
            top = min((1/tan(pi/(2*n))-.32-x*sin(i*pi/n))/cos(i*pi/n)
                      for i in range(-(n//2),n//2+1))
            yield 'fan',block(x-.04,x+.04,h,h+top,s*25.14-.05,s*25.14+.05)
        yield 'sill',block(-radius+.65,radius-.65,h-.2,h,25.14*s-.12,25.14*s+.12)


def members():
    yield 'snow',block(-34,34,-.6,0,-34,30)
    for x,n,h in [(-20,11,7),(0,15,12),(20,11,7)]:
        for role,m in hall(n,h):
            yield role,m.apply_translation([x,0,0])
        for i in range(5):
            yield 'tread',block(x-6,x+6,0,.5-.1*i,-25.4-.4*i,-25-.4*i)
