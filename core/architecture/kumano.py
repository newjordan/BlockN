"""Kumano-inspired mountain sanctuary. One climbing ring, open at the summit bridge."""
import numpy as np
import trimesh
from .kigumi import block
from .woolhall import cut_stock
from .yoshino import shrine, roof
from .garan import place

TURN = 288
RISE = .16
HEIGHT = 280*RISE
RADII = (17.6,23.4)


def bent(h):
    """Two stub tenons lock a common radial stringer with transverse tapered keys."""
    xs = [17,17.44,17.52,17.68,17.76,23.24,23.32,23.48,23.56,24]
    ys = [-1.2,-.98,-.82,-.65,-.5]
    zs = [-.32,-.17,.17,.32]
    def taper(m):
        v = m.vertices
        mask = v[:,1]==-.82
        v[mask,1] += .12*v[mask,2]
        return m
    yield 'radial',taper(cut_stock(xs,ys,zs,lambda i,j,k: not (
        (k==1 and j<3 and i in (1,2,3,5,6,7)) or (i in (2,6) and j==1))))
    for r in RADII:
        yield 'pile',taper(cut_stock([r+d for d in (-.4,-.16,-.08,.08,.16,.4)],
            [-h-3,*ys[:-1]],[-.39,-.17,.17,.39],lambda i,j,k: j==0 or
            (k==1 and 1<=i<=3 and not (j==2 and i==2))))
        yield 'kusabi',taper(block(r-.08,r+.08,-.98,-.82,-.55,.55))


def sweep(a,b,i,j,base,top):
    """Annular stock; i and j in tread units, end elevations relative to walking pitch."""
    m = block(a,b,0,1,i,j)
    r,t,u = m.vertices.copy().T
    angle = u*(2*np.pi/TURN)
    m.vertices[:] = np.column_stack((r*np.cos(angle),base+t*(top-base)+(u-8)*RISE,r*np.sin(angle)))
    return m


def station(i):
    h = (i-8)*RISE
    for role,m in bent(h):
        yield role,m
    for r in RADII:
        yield 'ishi',block(r-.68,r+.68,-h-3.6,-h-3,-.68,.68)
        yield 'hashira',block(r-.2,r+.2,-.5,3.2,-.2,.2)
        for k in range(4):
            d = .27+k*.14
            yield 'hijiki',block(r-d,r+d,3.2+k*.16,3.36+k*.16,-.24,.24)
    yield 'tie',block(16.7,24.3,3.84,4.14,-.16,.16)
    yield 'king',block(20.32,20.68,4.14,5.78,-.16,.16)


def ascent():
    for i in range(8,289,8):
        rot = trimesh.transformations.rotation_matrix(-i*2*np.pi/TURN,[0,1,0])
        rot[1,3] = (i-8)*RISE
        for role,m in station(i):
            yield role,m.apply_transform(rot)
        if i==288:
            break
        for r in RADII:
            for y in np.arange(0,(i-8)*RISE,4):
                yield 'nuki',sweep(r-.14,r+.14,i,i+8,y-(i-8)*RISE-2.6,y-(i-8)*RISE-2.25)
            yield 'rail',sweep(r-.105,r+.105,i,i+8,1,1.16)
            yield 'keta',sweep(r-.17,r+.17,i,i+8,4.14,4.44)
        yield 'ridge',sweep(20.3,20.7,i,i+8,5.78,6.31)
        for j in range(i,i+8):
            for r in (18.5,20.5,22.5):
                yield 'stringer',sweep(r-.17,r+.17,j,j+1,-.5,-.1)
            tread = sweep(17.9,23.1,j,j+1,-.1,.16)
            v = tread.vertices
            v[[2,3,6,7],1] = (j-7)*RISE
            yield 'tread',tread
            for r in RADII:
                if j%8:
                    yield 'renji',sweep(r-.055,r+.055,j-.1,j+.1,-.5,1)
                yield 'fascia',sweep(r+np.sign(r-20)*1.1-.07,r+np.sign(r-20)*1.1+.07,j,j+1,3.99,4.42)
            for side in (-1,1):
                for k in range(20):
                    a,b = sorted((20.5+side*k/5,20.5+side*(k+1)/5))
                    for l in range(2):
                        m = sweep(a,b,j+l*.5,j+(l+1)*.5,6.11,6.22)
                        d = np.hypot(*m.vertices[:,[0,2]].T)-20.5
                        m.vertices[:,1] += -.58*abs(d)+.4*(d/4)**4
                        yield 'bark' if (j+k+l)%4 else 'cedar',m
                for k in range(4):
                    a,b = sorted((20.5+side*k,20.5+side*(k+1)))
                    m = sweep(a,b,j,j+.3,5.93,6.11)
                    d = np.hypot(*m.vertices[:,[0,2]].T)-20.5
                    m.vertices[:,1] += -.58*abs(d)+.4*(d/4)**4
                    yield 'taruki',m


def members():
    for j in range(18):
        a = 24+(17-j)*.4
        yield 'approach',block(a,a+.4,-3.6,(j-17)*.2,3.1,4)
    # Landing ends on the same radial line as the first riser.
    m = block(17.9,24,-3.6,0,3.05,4)
    v = m.vertices
    v[v[:,2]==4,2] = v[v[:,2]==4,0]*np.tan(2*np.pi*8/TURN)
    yield 'approach',m
    yield from ascent()
    # Terraced rock needle below the honden and the high return gallery.
    for j in range(24):
        dy = (HEIGHT+3.6-1.3*.64)/24
        rock = trimesh.creation.cylinder(16.6-.15*(j%4)-j*.055,dy,sections=16)
        rock.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
        yield 'crag',rock.apply_translation([0,-3.6+(j+.5)*dy,0])
    for role,m in place(shrine(),4.48,0,1,.64):
        yield role,m.apply_translation([0,HEIGHT,0])
    for x in (7,10,14,19,22):
        for z in (.2,3.8):
            foot = HEIGHT-1.3*.64 if x<=14 else -3.6
            landing = z if x<=14 else (.9 if z<1 else 2.8)
            yield 'pile',block(x-.23,x+.23,foot,HEIGHT-.8,landing-.19,landing+.19)
        yield 'bearer',block(x-.25,x+.25,HEIGHT-.8,HEIGHT-.6,0,4)
        for z in (.2,3.8):
            yield 'hashira',block(x-.17,x+.17,HEIGHT,HEIGHT+3.95,z-.17,z+.17)
        yield 'tie',block(x-.17,x+.17,HEIGHT+3.95,HEIGHT+4.26,-.5,4.5)
    for z in (.2,3.8):
        yield 'sill',block(4.48,23.1,HEIGHT-.6,HEIGHT-.18,z-.19,z+.19)
        yield 'keta',block(6,23,HEIGHT+4.26,HEIGHT+4.52,z-.15,z+.15)
    for j in range(16):
        yield 'board',block(4.48,23.1,HEIGHT-.18,HEIGHT,j/4,(j+1)/4)
    for role,m in place(roof(3,17,4,0),23,2,1):
        yield role,m.apply_translation([0,HEIGHT,0])
