"""Orkney Thing — speculative eight-boat assembly about an open speaking ring."""
import numpy as np
from .hardanger_klink import strake
from .woolhall import block, cut_stock


def floor(draft=.09):
    """Forked oak floor through the keel; drive the two tusks from opposite ends."""
    if not .04 <= draft <= .16:
        raise ValueError('tusk slope')
    x = [-.8,-.62,-.24,.24,.62,.8]
    z = [-.4,-.25,.25,.4]
    yield 'keel',cut_stock(x,[15,16],[-1,*z,1],lambda i,j,k:k!=2 or i not in (1,3))
    m = cut_stock([-1.5,-.62,-.54,-.32,-.24,.24,.32,.54,.62,1.5],[14,15,16,16.3,16.6],z,
                  lambda i,j,k:j==0 or (i in (1,2,3,5,6,7) and k==1 and not (j==2 and i in (2,6))))
    def bevel(m):
        a,h,b = m.vertices.T
        h[h==16.3] += (np.sign(a)*draft*b)[h==16.3]
        return m
    yield 'floor',bevel(m)
    for i in (1,3):
        yield 'tusk',bevel(cut_stock([x[i]+.08,x[i+1]-.08],[16,16.3],[-.84,*z[1:3],.84],lambda *_:True))


def beam(z):
    return np.interp(z,[15,23,31,39,49],[5,8,9,8,3.8])


def half_hull():
    # Mould line: retain a constant flat at the keel, fan the lap beyond it.
    def loft(m):
        x,_,z = m.vertices.T
        x[:] = 1.5+(x-1.5)*(beam(z)-1.5)/8
        return m
    for i in range(16):
        a,b,c = 15-8*(np.arange(i,i+3)/16)**2
        plank = strake((a,b,c),1.5+i/2)
        for j in range(68):
            z = 15+j/2
            m = plank.copy().apply_scale([1,1,.5]).apply_translation([0,0,z])
            yield ('sea' if i%4 else 'tar'),loft(m)
            pin = block(1.5+i/2+.02,1.5+i/2+.06,a+.1,a+.26,z+.21,z+.29)
            pin.vertices[:,1] += 2*(b-a)*(pin.vertices[:,0]-1.5-i/2)
            yield 'gold',loft(pin)
        rib = block(1.5+i/2,2+i/2,-1,0,-.4,.4)
        rib.vertices[:,1] += a+2*(b-a)*(rib.vertices[:,0]-1.5-i/2)
        for z in range(16,49,2):
            yield 'rib',loft(rib.copy().apply_translation([0,0,z]))
    for z in range(16,49,2):
        x = beam(z)-.25
        yield 'ishi',block(x-.55,x+.55,0,.5,z-.55,z+.55)
        yield 'mast',block(x-.21,x+.21,.5,5.6,z-.28,z+.28)
        yield 'red',loft(block(9,9.5,5.6,6,z-.39,z+.39))
        for j in range(4):
            yield 'gold',block(x-.31,x+.31,4+j*.3,4.1+j*.3,z-.31,z+.31)
    for j in range(34):
        z = 15+j
        yield 'cover',block(.8,1.5,15,15.2,z,z+1)
        yield 'red',loft(block(9.22,9.5,5.65,6,z,z+1))
        for k in range(5):
            yield 'board',loft(block(1.5+k*1.6,3.1+k*1.6,0,.18,z,z+1))
    # Raked delegations flank a central stair aisle.
    for j in range(22):
        z = 20+j
        h = .18+.16*j
        w = beam(z)-1.55
        yield 'tread',block(0,1,0,h,z,z+1)
        yield 'bench',block(1,w,.18,h+.42,z,z+.48)
        if j:
            yield 'board',block(1,w,.18,h,z+.48,z+1)
        for k in range(int(w-1)):
            yield 'red',block(1.1+k,1.9+k,h+.42,h+.5,z+.04,z+.44)


def boat():
    for z in range(16,49,2):
        for role,m in floor():
            yield role,m.apply_translation([0,0,z])
    for role,m in half_hull():
        yield role,m
        yield role,m.copy().apply_scale([-1,1,1])
    yield 'board',block(-1.5,1.5,0,.18,15,49)
    for s,z in ((1,49),(-1,15)):
        # Swept stem with returning gilt crook.
        for i in range(28):
            m = block(-.56,.56,14+i*.4,14.4+i*.4,0,.7)
            _,y,d = m.vertices.T
            d[:] = z+s*(d+3*np.sin((y-14)*np.pi/11.2))
            if s<0:
                m.invert()
            yield 'gold' if i>22 or i%5==0 else 'red',m


def members():
    hull = list(boat())
    for i in range(8):
        a = i*np.pi/4
        c,s = np.cos(a),np.sin(a)
        rot = np.array([[c,0,s],[0,1,0],[-s,0,c]])
        for role,m in hull:
            n = m.copy()
            n.vertices = n.vertices @ rot.T
            yield role,n
        for j in range(15):
            for k in range(12):
                r = j or .001
                h = .18+.12*max(0,8-j)
                m = block(k-6,k-5,0,h,r,j+1)
                m.vertices[:,0] *= m.vertices[:,2]*np.tan(np.pi/8)/6
                m.vertices = m.vertices @ rot.T
                yield ('gold' if j in (4,8,13) else 'board'),m
