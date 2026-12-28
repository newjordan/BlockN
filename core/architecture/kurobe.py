"""Kurobe gorge votive crossing, an imagined five-span kakezukuri (Y up, m)."""
from core.architectural_geometry import extrude_profile
from .kigumi import block, mitesaki, sori, wedged_bent


def coupling():
    """Two parallel ties, one transverse draw slot. Opposed wedges meet on a ramp."""
    seam = [(-1.5,.5),(-1.5,-.2),(-.95,-.2),(-.95,.2),(-.55,.2),
            (-.55,0),(-.18,0)]
    far = [(-x,-y) for x,y in reversed(seam)]
    for z in (-.4,.4):
        for sign,role in ((-1,'west'),(1,'east')):
            # West stock lies below seam; cut half the slot from each stock.
            path = [(10*sign,.5),*seam,(-.18,.18*sign),(.18,.18*sign),*far,(10*sign,-.5)]
            yield role,extrude_profile(path,.44).apply_translation([0,0,z])
    for sign,role in ((-1,'lower'),(1,'upper')):
        key = block(-.18,.18,min(0,.18*sign),max(0,.18*sign),-.94,.94)
        v = key.vertices
        v[v[:,1]==0,1] = v[v[:,1]==0,2]/9.4
        yield role,key


def trestle(depth):
    for x in (-2,2):
        for z in (-3,-1,1,3):
            yield 'pad',block(x-.65,x+.65,-depth-.6,-depth,z-.65,z+.65)
            yield 'mast',block(x-.34,x+.34,-depth,-5.8,z-.34,z+.34)
        for h in range(8,depth,4):
            yield 'girt',block(x-.15,x+.15,-h,-h+.42,-4,4)
            for s in (-1,1):
                brace = block(x-.18,x+.18,-h-4,-h,3*s-.14,3*s+.14)
                brace.vertices[:,0] += s*.52
                brace.vertices[:,2] += (brace.vertices[:,1]+h)*1.5*s
                yield 'brace',brace
    for z in (-3,-1,1,3):
        for h in range(9,depth,4):
            yield 'tie',block(-2.7,2.7,-h,-h+.4,z-.16,z+.16)
    for i in range(4):
        a,b,y = 3+i*1.3,4+i,-5.8+i*1.15
        for z in (-3,-1,1,3):
            yield 'arm',block(-a,a,y,y+.6,z-.3,z+.3)
        for s in (-1,1):
            x = s*(a-.4)
            yield 'saddle',block(x-.32,x+.32,y+.6,y+1.15,-b,b)
    # Additional central bearings flush with last saddles.
    for x in (-2,2):
        yield 'saddle',block(x-.32,x+.32,-1.75,-1.2,-7,7)
    for z in (-6,-5,-4,4,5,6):
        yield 'outrigger',block(-7,7,-1.2,-.2,z-.24,z+.24)
    for i in range(56):
        x = -7+i/4
        yield 'board',block(x,x+.25,-.2,0,-7,7)


def pavilion(levels):
    for k in range(levels):
        r,h = 5-2*k,7*k
        for s in (-1,1):
            z = s*r
            yield 'plate',block(-r-.5,r+.5,h+6.8,h+7,z-.24,z+.24)
            for x in range(-r,r+1,2):
                yield 'post',block(x-.22,x+.22,h,h+5,z-.22,z+.22)
                yield from mitesaki(x,h+5,z,s)
                if k and x<r:
                    yield 'paper',block(x,x+2,h,h+5,z-.05,z+.05)
                    for j in range(8):
                        u = x+j/4
                        yield 'renji',block(u,u+.05,h,h+5,z-.1,z+.1)
            if k:
                yield 'paper',block(z-.05,z+.05,h,h+5,-r,r)
        for x in range(-r,r+1,2):
            yield 'beam',block(x-.2,x+.2,h+7,h+7.4,-r,r)
        if k+1<levels:
            yield 'loft',block(-r,r,h+6.6,h+7,-r+.24,r-.24)
        yield from sori(r+3,r+3,r+2.94 if k+1==levels else 4.9,5,7.4+h,rows=12)
    top = 7*levels+5.4
    yield 'spire',block(-.14,.14,top-.2,top+3,-.14,.14)
    for i in range(9):
        w = .66-.055*i
        yield 'ring',block(-w,w,top+i*.3,top+i*.3+.12,-w,w)
    for x in (-6,6):
        for role,m in wedged_bent(2.9,0,0,4.6):
            m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]
            yield role,m.apply_translation([x,0,0])


def members():
    for i,x in enumerate(range(-50,51,20)):
        depth = 20+8*min(i,5-i)
        yield 'rock',block(x-4,x+4,-40,-depth-.6,-5,5)
        for group in (trestle(depth),pavilion(1+int(i in (0,2,3,5)))):
            for role,m in group:
                yield role,m.apply_translation([x,0,0])
    for x in range(-40,41,20):
        for z in (-2.5,0,2.5):
            for role,m in coupling():
                yield role,m.apply_translation([x,-.7,z])
        for i in range(24):
            u = x-3+i*.25
            yield 'board',block(u,u+.25,-.2,0,-3.5,3.5)
    for x in (-53.5,53.5):
        for z in (-2.5,0,2.5):
            yield 'end',block(x-3.5,x+3.5,-1.2,-.2,z-.6,z+.6)
    for s in (-1,1):
        for i in range(6):
            x = -50+20*i
            yield from fence(x-7,x+7,7*s,False)
            for u in (x-7,x+7):
                yield from fence(*sorted((3.5*s,7*s)),u,True)
            if i<5:
                yield from fence(x+7,x+13,3.5*s,False)


def fence(a,b,c,turn):
    def stock(l,r,y,h,w):
        if turn:
            return block(c-w,c+w,y,h,l,r)
        return block(l,r,y,h,c-w,c+w)
    for i in range(round((b-a)*4)):
        u = a+.125+i/4
        yield 'picket',stock(u-.045,u+.045,0,1.1,.05)
    for y in (.25,1.1):
        yield 'rail',stock(a,b,y,y+.14,.12)
