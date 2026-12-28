"""Nyatapola-inspired Newar shrine. Dimensions in metres, Y up."""
from math import pi
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import cut_stock


def tundal():
    """Blind heel housing with transverse lock and a plumb-ended raking shaft."""
    y = [-.4,-.25,-.15,0]
    z = [-.14,-.05,.05,.14]
    yield 'seat',cut_stock([-.38,-.13,.13,.38],[-.56,*y],[-.36,*z,.55],
                           lambda i,j,k: not (i==1 and j and 1<=k<=3 or j==2 and k==2))
    shaft = cut_stock([-.24,-.13,.13,.24],[*y,2.6],[-.24,*z,.24],
                      lambda i,j,k: j==3 or i==1 and 1<=k<=3 and (j,k)!=(1,2))
    shaft.vertices[:,2] -= shaft.vertices[:,1].clip(min=0)*2.4/2.6
    yield 'shaft',shaft
    yield 'lock',block(-.5,.5,-.25,-.15,-.05,.05)
    # Alternating recessed necks and flared lotus collars on the outer face.
    for i in range(12):
        w = (.16,.26,.21,.12)[i%4]
        m = block(-w,w,.1+i*.2,.3+i*.2,-.39,-.24)
        x,y,z = m.vertices.T
        x *= 1+2*(y-y.mean())
        z -= y*2.4/2.6
        yield ('gold' if i%4==1 else 'lotus'),m


def face(a,top):
    for x in range(1-a,a,2):
        yield 'post',block(x-.23,x+.23,0,.94,-a+.24,-a+.7)
        yield 'post',block(x-.23,x+.23,1.5,4.1,-a+.24,-a+.7)
        for role,m in tundal():
            yield role,m.apply_translation([x,1.5,-a])
        if x<a-1 and x!=-2 and x!=0:
            yield 'brick',block(x+.23,x+1.77,0,4.1,-a+.72,-a+1)
            for n in range(7):
                u = x+.32+n*.22
                yield 'renji',block(u,u+.08,1.54,3.6,-a+.58,-a+.72)
    yield 'nuki',block(-a,a,4.1,4.5,-a-.25,-a+.8)
    yield 'purlin',block(-a-2.4,a+2.4,4.1,4.5,-a-2.7,-a-2.1)
    yield 'gold',block(-a-2.7,a+2.7,4.32,4.42,-a-2.8,-a-2.7)
    # Radial rafters meet the next storey's sill; tile bed rises above them.
    inner = .5 if top else a-2
    count = 6*(a+3)
    for i in range(count):
        for j in range(-1,16):
            if j<0:
                m = block(i+.23,i+.77,0,.23,0,16)
            else:
                m = block(i,i+1,.23,.34,j,j+1)
            x,y,z = m.vertices.T
            t = z/16
            radius = (a+3)*(1-t)+inner*t
            x[:] = (2*x/count-1)*radius
            y += 4.5+1.5*t
            z[:] = -radius
            yield ('rafter' if j<0 else 'kawara'),m


def members():
    yield 'approach',block(-29,29,-.5,0,-30,27)
    for j in range(5):
        a,y = 24-2.4*j,2*j
        yield 'brick',block(-a,a,y,y+1.78,-a,a)
        yield 'sangi',block(-a-.08,a+.08,y+1.78,y+2,-a,a)
        for i in range(10):
            z = -a-2.4+i*.24
            yield 'tread',block(-3,3,y,y+.2*(i+1),z,z+.24)
        for x in (-4,4):
            yield 'ishi',block(x-.86,x+.86,y+2,y+2.65,-a,-a+2)
            for n,w in enumerate((.62,.45,.52,.3,.13)):
                yield 'sangi',block(x-w,x+w,y+2.65+.4*n,y+3.05+.4*n,-a+1-w,-a+1+w)
    for j in range(5):
        a,y = 11-2*j,10+6*j
        for k in range(4):
            turn = rotation_matrix(k*pi/2,[0,1,0])
            for role,m in face(a,j==4):
                yield role,m.apply_transform(turn).apply_translation([0,y,0])
        for x in range(-a*2,a*2):
            yield 'board',block(x*.5,x*.5+.5,y-.18,y,-a,a)
        for x in range(2-a,a,2):
            yield 'tie',block(x-.2,x+.2,y+5.4,y+5.82,2-a,a-2)
            for z in range(2-a,a,2):
                yield 'shinbashira',block(x-.21,x+.21,y,y+5,z-.21,z+.21)
                yield 'nuki',block(x-.2,x+.2,y+5,y+5.4,z-.65,z+.65)
    for j,w in enumerate((.55,.86,.7,.55,.45,.38,.29,.19,.09)):
        yield 'gold',block(-w,w,40+.45*j,40.45+.45*j,-w,w)
