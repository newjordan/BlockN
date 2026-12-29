"""Aizu rice exchange, speculative snow-country raised treasury towers (Y up, m)."""
import numpy as np
from .kigumi import block, sori, tokyo
from .woolhall import cut_stock


def saddle():
    """Continuous chamfered stilt through nezumi-gaeshi and crosshead; sliding key pair."""
    def grid(r):
        return [-r,-.2,.2,r]
    post = cut_stock(grid(.48),[.4,4,4.8,5.04,5.28],[-.48,-.2,-.12,.12,.2,.48],
                     lambda i,j,k:j==0 or i==1 and 1<=k<=3 and (j,k)!=(2,2))
    v = post.vertices
    # Rotate each cap diagonal through the corner before flattening the chamfer.
    for f in post.faces:
        if np.ptp(v[f,1])==0 and np.allclose(np.ptp(v[f][:,[0,2]],axis=0),.28):
            x,z = np.sign(v[f[0],[0,2]])
            if x*z>0 and v[f[0],1]<1 or x*z<0 and v[f[0],1]==4:
                # Quarter-turn indices within this square, preserving winding.
                a,b = v[f,0].copy(),v[f,2].copy()
                for j in range(3):
                    target = [x*(.68-abs(b[j])),v[f[j],1],z*abs(a[j])]
                    f[j] = np.linalg.norm(v-target,axis=1).argmin()
    for x,z in ((0,2),(2,0)):
        mask = (abs(v[:,x])>.47)&(abs(v[:,z])>.47)
        v[mask,x] *= .34/.48
        v[mask,z] *= .34/.48
    yield 'stilt',post
    for role,r,h,y in [('guard',1.42,1.42,[4,4.24]),('head',1.3,.86,[4.24,4.8])]:
        yield role,cut_stock(grid(r),y,grid(h),lambda i,j,k:(i,k)!=(1,1))
    for upper in (False,True):
        key = cut_stock([-1,-.2,.2,1],[4.8,5.04],[-.12,.12],lambda *a:True)
        v = key.vertices
        mask = v[:,1]==(4.8 if upper else 5.04)
        v[mask,1] = 4.92+.09*v[mask,0]
        yield 'lightkey' if upper else 'darkkey',key


def tower(levels):
    joint = list(saddle())
    for z in range(-8,9,4):
        for x in range(-8,9,4):
            yield 'ishi',block(x-.8,x+.8,0,.4,z-.8,z+.8)
            for role,m in joint:
                yield role,m.copy().apply_translation([x,0,z])
        for s in (-1,1):
            a = z+s*.56
            yield 'joist',block(-10,10,4.8,5.4,a-.21,a+.21)
    for i in range(levels):
        r,y = 8-i,5.6+6*i
        for j in range(-4*r-8,4*r+8):
            yield 'board',block(j/4,j/4+.25,y-.2,y,-r-2,r+2)
        for x in (-3,3):
            for z in (-3,3):
                yield 'mast',block(x-.31,x+.31,y,y+5.4,z-.31,z+.31)
        for t in range(4):
            def wall():
                for a in np.linspace(-r,r,7):
                    if a>-r:
                        yield 'hashira',block(a-.21,a+.21,y,y+4.5,r-.21,r+.21)
                    yield from tokyo(a,y+4.5,r,1)
                    if i or t or abs(a)>1:
                        yield 'railpost',block(a-.08,a+.08,y,y+1.1,r+1.6,r+1.76)
                for h in (.38,1.1):
                    for a,b in ((-r-1.76,-1.2),(1.2,r+1.76)) if not i and t==0 else ((-r-1.76,r+1.76),):
                        yield 'rail',block(a,b,y+h,y+h+.11,r+1.58,r+1.78)
                yield 'keta',block(-r-.25,r+.25,y+5.14,y+5.4,r-.25,r+.25)
                for k in range(15):
                    h = y+.3*k
                    for s in (-1,1):
                        a,b = sorted([s*(1.2 if k<10 else 0),s*(r+.44)])
                        m = block(a,b,h,h+.3,r-.16,r+.16)
                        m.vertices[m.vertices[:,1]>h+.2,2] -= .15
                        yield 'cedar' if k%2 else 'heart',m
                yield 'plaster',block(-1.2,1.2,y+3,y+4.45,r+.19,r+.22)
                for j in range(-6,7):
                    yield 'renji',block(.19*j-.036,.19*j+.036,y+3,y+4.5,r+.22,r+.32)
                yield 'shutter',block(1.25,3.65,y,y+3,r+.22,r+.35)
                for h in (.2,2.6):
                    yield 'gilt',block(1.25,3.65,y+h,y+h+.15,r+.35,r+.39)
            for role,m in wall():
                for _ in range(t):
                    m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[1,-1]
                yield role,m
        top = i==levels-1
        for x in (-3,3):
            yield 'tie',block(x-.32,x+.32,y+5.4,y+5.8,-r-1,r+1)
        for j in range(-r,r+1):
            for a,b in ((-r-1,-3.32),(-2.68,2.68),(3.32,r+1)):
                yield 'beam',block(a,b,y+5.4,y+5.8,j-.18,j+.18)
        for s in (-1,1):
            for j in range(-r,r+1):
                a,b = sorted([s*r,s*(r+3)])
                m = block(a,b,y+5.4,y+5.62,j-.09,j+.09)
                m.vertices[:,1] -= .34*(abs(m.vertices[:,0])-r)
                yield 'cantilever',m
        for role,m in sori(r+3,r+3,r+2.8 if top else 2,8 if top else 1.03,y+4.6,10 if top else 4):
            yield 'snow' if role=='kawara' else role,m
    yield 'spire',block(-.19,.19,y+5.8,y+16,-.19,.19)
    for j in range(9):
        w = .91-.08*j
        yield 'gilt',block(-w,w,y+12.8+j*.35,y+12.98+j*.35,-w,w)


def members():
    yield 'court',block(-57,57,-.6,0,-39,49)
    for x,z,n in [(0,0,4),(0,28,3),(0,-28,3)]+[(s*33,t*16,2) for s in (-1,1) for t in (-1,1)]:
        for role,m in tower(n):
            if x==0 and z!=28:
                m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[1,-1]
            yield role,m.apply_translation([x,0,z])
        for j in range(28):
            a = 10+(27-j)*.31
            for role,lo,hi,h in [('tread',-1.2,1.2,.2),('stringer',-.97,-.74,-.48),('stringer',.74,.97,-.48)]:
                bottom = max(0,.2*j+min(h,0))
                if role=='stringer' and not j:
                    continue
                m = block(lo,hi,bottom,.2*j+max(h,0),a,a+.31)
                if x==0 and z!=28:
                    m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[1,-1]
                yield role,m.apply_translation([x,0,z])
