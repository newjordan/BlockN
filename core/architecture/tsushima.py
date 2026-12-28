"""Owari Tsushima-inspired river court. Invented folding lantern fans, metres Y up."""
from math import pi, cos
import trimesh
from .kigumi import block
from .mino import lantern, sleeve


def step(angle=0., pull=0.):
    """Two axes in three leaves: fixed round axle, sliding square heel bolt."""
    if not 0 <= angle <= pi/2 or not 0 <= pull <= 1.2 or (angle and pull < 1.08):
        raise ValueError('clear heel before striking mast')
    axle = trimesh.creation.cylinder(radius=.15,height=1.64,sections=48)
    axle.vertices[:] = axle.vertices[:,[2,0,1]]
    yield 'axle',axle
    yield 'bolt',block(pull-.78,pull+.78,-1.16,-1,-.08,.08)
    turn = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    for x,w in ((-.5,.4),(.5,.4),(0,.6)):
        def leaf(m):
            m.apply_translation([x,0,0])
            return m if x else m.apply_transform(turn)
        yield 'eye',leaf(sleeve(w,.155,.36,square_out=True))
        yield 'socket',leaf(sleeve(w,.08,.36,True,True).apply_translation([0,-1.08,0]))
        yield 'web',leaf(block(-w/2,w/2,-.72,-.36,-.36,.36))
        if x:
            yield 'foot',leaf(block(-w/2,w/2,-2.6,-1.44,-.36,.36))


def fan(angle, colour):
    yield from step(angle,1.2 if angle else 0)
    turn = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    yield 'mast',block(-.27,.27,.36,15,-.27,.27).apply_transform(turn)
    for j in range(13):
        n = round(8*cos(j*pi/26))
        y = 2+j
        r = .7*n+.32
        yield 'yard',block(-r,r,y,y+.1,-.55,-.27).apply_transform(turn)
        for i in range(-n,n+1):
            x = .7*i
            for role,a,b,w in [('cord',-.18,0,.025),('rim',-.24,-.18,.14),
                               (colour if abs(i)==n or j%4==0 else 'light',-.76,-.24,.245),
                               ('rim',-.82,-.76,.14)]:
                yield role,block(x-w,x+w,y+a,y+b,-.52-w,-.52+w).apply_transform(turn)


def boat(colour):
    # Loft the shell, strakes and deck to common transverse stations.
    def plank(i,a,b,h,k):
        m = block(a,b,h,k,i,i+1)
        x,y,z = m.vertices.T
        t = (abs(z).clip(min=3)/16-3/16)**4
        x *= (1-.95*t)*(1+.18*y)
        y += 1.1*t
        return m
    for end in (-19,18):
        yield "stem",plank(end,-3.78,3.78,-1.65,-.2)
    for i in range(-19,19):
        yield 'keel',plank(i,-.27,.27,-2.15,-1.85)
        yield 'sole',plank(i,-4,4,-1.85,-1.65)
        yield 'deck',plank(i,-4,4,-.2,0)
        for s in (-1,1):
            x = s*3.89
            for j in range(8):
                h = -1.65+j*.29
                yield 'lacquer' if j==6 else 'strake',plank(i,x-.11,x+.11,h,h+.29)
            yield 'gold',plank(i,x-.14,x+.14,.67,.78)
    for s in (-1,1):
        for role,m in fan(0,colour):
            m.vertices[:,::2] *= s
            yield role,m.apply_translation([0,2.6,s*2])
        for i in range(14):
            x,z = s*2.9,i-6.5
            yield 'rail',block(x-.06,x+.06,0,1,z-.06,z+.06)
        yield 'gold',block(x-.09,x+.09,1,1.12,-6.6,6.6)


def members():
    yield 'river',block(-48,48,-1.42,-1.4,-38,19)
    for i,c in enumerate(('red','jade','red','jade','red')):
        for role,m in boat(c):
            yield role,m.apply_translation([16*(i-2),0,-4*abs(i-2)])
    for x in (-32,0,32):
        r = 10 if x else 16
        for role,m in lantern(r,0,True):
            yield role,m.apply_translation([x,0,38])
    for i in range(-46,46):
        yield 'board',block(i,i+1,-.4,0,19,56)
        if i%3==0:
            for z in range(20,56,4):
                yield 'pile',block(i-.22,i+.22,-2,-.4,z-.22,z+.22)
