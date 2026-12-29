"""Eryri Senedd — conjectural Welsh oak parliament climbing a mountain saddle."""
from .woolhall import block, cut_stock


def hammer(draft=.12):
    """Shouldered hammer through a pendant; opposed tusks driven from either cheek."""
    xs = [7,7.6,7.82,7.98,8.22,8.38,8.6,12.5]
    ys = [10,10.24,10.4,10.6,10.76,11]
    zs = [-.45,-.25,.25,.45]
    def rake(m):
        x,y,z = m.vertices.T
        for c,s in ((7.9,1),(8.3,-1)):
            q = abs(x-c)<.09
            x[q] += (x[q]-c)*draft*s*z[q]
        return m
    def tongue(i,j,k):
        return i==6 or (k==1 and 1<=j<=3)
    def slot(i,j):
        return i in (2,4) and j==2
    yield 'hammer',rake(cut_stock(xs,ys,zs,lambda i,j,k: tongue(i,j,k) and not slot(i,j)))
    yield 'pendant',rake(cut_stock(xs[1:-1],[8,*ys,15.4],zs,lambda i,j,k:
        not tongue(i+1,j-1,k) and not slot(i+1,j-1)))
    for i in (2,4):
        yield 'tusk',rake(cut_stock(xs[i:i+2],ys[2:4],[-.72,*zs,.72],lambda *p: True))


def slope(a,b,h,d,w):
    m = block(a,b,h,h+d,-w,w)
    m.vertices[:,1] -= m.vertices[:,0]
    return m


def half_frame():
    for role,m in hammer():
        if role=='pendant':
            x,y,_ = m.vertices.T
            q = y>15
            y[q] = 24-x[q]
        yield role,m
    yield 'post',block(11.6,12.5,0,10,-.45,.45)
    yield 'principal',slope(0,13,24,.64,.4)
    # Trim the pendant head to the principal's soffit.
    for a,b in ((8.6,11.6),(11.6,12.5)):
        cap = block(a,b,11,12,-.4,.4)
        x,y,_ = cap.vertices.T
        y[y==12] = 24-x[y==12]
        yield 'heel',cap
    for a,b,top,drop,depth in ((0,7.6,21,7,.74),(8.6,11.6,10,4.5,.55)):
        for i in range(16):
            m = block(i/16,(i+1)/16,-depth,0,-.32,.32)
            x,y,_ = m.vertices.T
            y += top-drop*x**2
            x[:] = a+(b-a)*x
            yield 'arch',m
    for j in range(10):
        a = .2+j*.74
        yield 'spandrel',block(a,a+.16,21-7*(a/7.6)**2,24-a-.16,-.14,.14)
    for j in range(5):
        w = .51-.085*j
        yield 'gold' if j%2==0 else 'red',block(8.1-w,8.1+w,7.8-.2*j,8-.2*j,-w,w)


def side():
    for z in range(-8,9,4):
        for role,m in half_frame():
            yield role,m.apply_translation((0,0,z))
    for i in range(26):
        a = i*.5
        yield 'purlin',slope(a,a+.25,24.64,.25,10)
        for j in range(40):
            m = slope(a,a+.5,24.89,.12,.249)
            band = (i+abs(j%20-9.5)-.5)%13
            role = 'silver' if band==0 else 'green' if band==1 else ('slate','blue')[(i+j//3)%2]
            yield role,m.apply_translation((0,0,-9.75+j*.5))
    for j in range(80):
        z = -10+j*.25
        yield 'red' if j%4==0 else 'oak',block(12.5,12.64,0,5,z,z+.25)
        yield 'light' if j%4 else 'oak',block(12.5,12.64,5,10.9,z,z+.25)
        yield 'board',block(2,12.5,-.3,0,z,z+.25)
    for j in range(-4,5):
        for i in range(7):
            x = 3.5+i
            h = .45+.34*i
            yield 'bench',block(x,x+.94,0,h,2*j-.88,2*j+.88)
            yield 'seat',block(x,x+.95,h,h+.1,2*j-.89,2*j+.89)


def members():
    for n in range(-2,3):
        h,z = 5*(2-abs(n)),20*n
        yield 'plinth',block(-13,13,-2,h-.3,z-10,z+10)
        for s in (-1,1):
            for role,m in side():
                yield role,m.apply_scale([s,1,1]).apply_translation((0,h,z))
        yield 'ridge',block(-.24,.24,h+25.01,h+25.45,z-10,z+10)
        yield 'board',block(-2,2,h-.3,h,z-10,z+10)
        if n:
            s = 1 if n>0 else -1
            for j in range(-50,50):
                a = j*.25
                pane = block(a,a+.25,h+25.01,h+29,-.09,.09)
                x,y,_ = pane.vertices.T
                y -= abs(x)
                yield 'gold' if j%4==0 else 'light',pane.apply_translation((0,0,z-s*10))
            for i in range(25):
                t = z-s*(10-.16-i*.32)
                yield 'tread',block(-2,2,h,h+5-.2*i,t-.16,t+.16)
    for s in (-1,1):
        for j in range(-50,50):
            x = j*.25
            bottom = 5 if abs(x+.125)<3 else 0
            yield 'red' if j%3==0 else 'light',block(x,x+.25,bottom,24-max(abs(x),abs(x+.25)),
                                                     s*49.9-.1,s*49.9+.1)
