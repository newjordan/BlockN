"""Klink — invented Hardanger three-keel boat cathedral. Metres, Y up."""
from numpy import sin, cos, pi
from .woolhall import block, cut_stock


def crown(u):
    # Rib stations at half metres, straight bevels between moulds.
    return 30-14*(u/12)**2


def knee(t=.1):
    """Through hammer with transverse draw wedge and grown curved haunch."""
    if not .05 <= t <= .16:
        raise ValueError('draw slope')
    post = cut_stock([11,11.5,12],[.5,13,14,16],[-.52,-.25,.25,.52],
                     lambda i,j,k: j!=1 or k!=1)
    x,y,_ = post.vertices.T
    y[y==16] = crown(x[y==16])
    yield 'mast',post
    beam = cut_stock([8,11,12,12.36,13],[13,13.3,13.7,14],[-.46,-.25,.25,.46],
                     lambda i,j,k: i==0 or k==1 and not(i==2 and j==1))
    for role,m in [('hammer',beam),('draw',block(12,12.36,13.3,13.7,-1,1))]:
        x,y,z = m.vertices.T
        x[x==12.36] += t*z[x==12.36]
        yield role,m
    # Quarter cove cut on the inside edge of the knee.
    haunch = cut_stock([0,1],[i/16 for i in range(17)],[-.32,.32],lambda *p: True)
    x,y,_ = haunch.vertices.T
    x[:] = 11-(1-x)*(.24+2.56*(1-(1-y*y)**.5))
    y[:] = 8+5*y
    yield 'haunch',haunch
    leg = block(8,8.5,14,15,-.3,.3)
    x,y,_ = leg.vertices.T
    y[y==15] = crown(x[y==15])
    yield 'leg',leg


def strake(a,b):
    """Rebated lap: upper outboard lip covers next lower inboard lip."""
    m = cut_stock([0,.08,.5,.58],[0,.1,.2],[0,1],
                  lambda i,j,k: i==1 or i==2*j)
    x,y,_ = m.vertices.T
    # Both lips follow the NEXT facet after the knuckle.
    lo,mid,hi = a
    y[:] += lo+2*(mid-lo)*x.clip(max=.5)+2*(hi-mid)*(x-.5).clip(min=0)
    x[:] += b
    return m


def shell(radius,base,rise):
    def profile(i):
        return base+rise*(1-(i/(2*radius))**2)
    for i in range(2*radius):
        a,b,c = map(profile,(i,i+1,i+2))
        rib = block(i/2,i/2+.5,-.65,0,-.32,.32)
        x,y,_ = rib.vertices.T
        y[:] += a+.65+(b-a)*(2*x-i)
        for z in range(-36,37,3):
            yield 'rib',rib.copy().apply_translation([0,0,z])
        plank = strake((a+.65,b+.65,c+.65),i/2)
        for z in range(-38,38):
            yield ('tar' if (z+3*i)%7 else 'sea'),plank.copy().apply_translation([0,0,z])
    for s in (-1,1):
        z = 36.7*s
        for i in range(radius*8):
            x = i/8
            top = profile((i+1)/4)
            sill = 10 if radius==12 and x<3 else 0
            yield 'stave',block(x,x+.125,sill,top+.65,z-.12,z+.12)
            h = top-1.4
            for j in range(3):
                y = h-j*.52-.38*cos(x*pi)
                yield ('gold' if j==1 else 'red'),block(x,x+.125,y,y+.26,z+s*.17-.05,z+s*.17+.05)
            if radius==12 and x<10.5:
                y = 14+4*cos(x*pi/12)**2
                yield ('light' if i%4 else 'gold'),block(x,x+.125,y-2,y+2,z+s*.18-.06,z+s*.18+.06)


def keel(x,y):
    yield 'red',block(x-.25,x+.25,y-.2,y+.7,-38,38)
    for s in (-1,1):
        # Scroll stem, tapering into the eye.
        for i in range(64):
            m = block(-.24,.24,-1,1,i,i+1)
            _,v,u = m.vertices.copy().T
            angle = u*pi/40
            radius = 4-.05*u-v*(.45-.004*u)
            m.vertices[:,1] = y+4-radius*cos(angle)
            m.vertices[:,2] = 38+radius*sin(angle)
            if s<0:
                m.apply_scale([1,1,-1])
            yield ('gold' if i%8<2 else 'red'),m.apply_translation([x,0,0])


def members():
    yield 'ishi',block(-24,24,-1,-.2,-40,40)
    for i in range(-92,92):
        for j in range(-10,10):
            yield ('pine' if i%4 else 'board'),block(i/4,(i+1)/4,-.2,0,j*4,j*4+4)
    yield from keel(0,30.85)
    for s in (-1,1):
        yield from keel(s*17,11.85)
        for offset,r,base,rise in [(0,12,16,14),(17,5,7,4),(-17,5,7,4)]:
            for role,m in shell(r,base,rise):
                m.apply_scale([s*(-1 if offset<0 else 1),1,1])
                yield role,m.apply_translation([abs(offset)*s,0,0])
        for z in range(-36,37,3):
            for role,m in knee():
                yield role,m.apply_scale([s,1,1]).apply_translation([0,0,z])
            for u in (11.5,21.75):
                x = s*u
                yield 'ishi',block(x-.72,x+.72,0,.5,z-.72,z+.72)
            m = block(21.5,22,.5,7,z-.32,z+.32)
            x,y,_ = m.vertices.T
            y[y==7] += (22-x[y==7]) * 1.52
            yield 'mast',m.apply_scale([s,1,1])
        for j in range(-12,12):
            for h in (8,11.6,15):
                yield "red",block(11.18,11.82,h,h+.32,j*3+.52,j*3+2.48).apply_scale([s,1,1])
            for i in range(7):
                z = j*3+.52+i*.28
                yield ("gold" if i%2 else "light"),block(11.45,11.55,8.32,11.6,z,z+.28).apply_scale([s,1,1])
        x = s*22.15
        for i in range(-144,144):
            z = i/4
            yield 'red',block(x-.15,x+.15,0,2,z,z+.25)
            yield ('stave' if i%12<3 else 'light'),block(x-.14,x+.14,2,7,z,z+.25)
        for z in range(-32,33,2):
            x = s*5
            yield 'pine',block(x-3,x+3,.48,.64,z-.3,z+.3)
            for u in (-2.6,2.6):
                yield 'stave',block(x+u-.1,x+u+.1,0,.48,z-.24,z+.24)
