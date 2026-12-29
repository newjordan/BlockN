"""Himeji Taiko — conjectural nine-drum muster terrace. Metres, Y up."""
import numpy as np
import trimesh
from .garan import place
from .hikone_kaidan import journal
from .kigumi import block, mitesaki, sori, wedged_bent
from .renritsu import members as fortress
from .woolhall import cut_stock

BAYS = range(-32,33,8)


def shoe(w=.05):
    """Blind socket in a sleeper, locked through both cheeks by a raking drift."""
    X = [-.18,-w,w,.18]
    Y = [-1,-.91,-.75-w,-.75+w,-.55,-.32]
    Z = [-.43,-.16,.16,.43]
    def rake(m):
        x,y,z = m.vertices.T
        mask = abs(y+.75)<.09
        y[mask] += .09*z[mask]
        return m
    yield 'sleeper',rake(cut_stock(X,Y[:-1],Z,lambda i,j,k:not ((j and k==1) or (i==1 and j==2))))
    yield 'tenon',rake(cut_stock(X,Y[1:],[-.32,-.16,.16,.32],
                                lambda i,j,k:j==3 or (k==1 and not(i==j==1))))
    yield 'drift',rake(block(-w,w,Y[2],Y[3],-.54,.54))


def bearing():
    yield 'axle',journal(-.71,.71,.115)
    for s in (-1,1):
        x = s*.42
        yield 'cheek',journal(x-.18,x+.18,.115,.32)
        yield 'collar',journal(.655*s-.055,.655*s+.055,.115,.19)
        yield from place(shoe(),x,0)


def beater():
    yield 'boss',journal(-.215,.215,.12,.31)
    yield 'bachi',block(-.09,.09,.31,2.75,-.09,.09)
    yield 'hammer',block(-.18,.18,2.75,3.25,-.24,.24)
    for i in range(6):
        y = 2.35+i*.06
        yield 'wrap',block(-.09,.09,y,y+.04,-.11,-.09)


def taiko():
    # Radially sawn shell; matching polygons for hide, iron hoops and staves.
    for i in range(48):
        m = block(0,1,0,1,-1.5,1.5)
        u,v = m.vertices[:,:2].copy().T
        a = (i+1-u)*np.pi/24
        m.vertices[:,:2] = np.column_stack((np.cos(a),np.sin(a)))*(1.72+.23*v[:,None])
        yield 'aka' if i%2 else 'beni',m
    for s in (-1,1):
        yield 'hide',trimesh.creation.cylinder(1.95,.1,sections=48).apply_translation([0,0,1.55*s])
        yield 'hoop',trimesh.creation.annulus(1.95,2,.22,sections=48).apply_translation([0,0,1.39*s])
        for a in np.arange(48)*np.pi/24:
            yield 'stud',trimesh.creation.cylinder(.065,.05,sections=8).apply_translation(
                [1.82*np.cos(a),1.82*np.sin(a),1.625*s])


def groups():
    for x in BAYS:
        yield (x,6,0),taiko()
        for s in (-1,1):
            yield (x+s*.82,3,-1.84),beater()


def terrace():
    yield 'dais',block(-36,36,0,1.84,-6,6)
    for i in range(48):
        yield 'board',block(-36,36,1.84,2,-6+i/4,-5.75+i/4)
    for x in BAYS:
        for s in (-1,1):
            for role,m in bearing():
                yield role,m.apply_translation([x+s*.82,3,-1.84])
            z = s*1.39
            yield 'stand',block(x-1.6,x+1.6,2,4,z-.28,z+.28)
            for j in range(15):
                u = x-1.4+.2*j
                yield 'batten',block(u-.055,u+.055,2,3.9,z-.34,z-.28)
    for i in range(10):
        yield 'tread',block(-8,8,0,2-i*.2,-6.4-.4*i,-6-.4*i)
    for c in (-24,0,24):
        h = 11 if c else 15
        for x in (c-11.7,c-4,c+4,c+11.7):
            yield from place(wedged_bent(4,0,2,h),x,0,1)
            for s in (-1,1):
                yield from mitesaki(x,h,s*4,s)
        for s in (-1,1):
            yield 'keta',block(c-12,c+12,h+1.8,h+2.2,s*5.2-.22,s*5.2+.22)
        yield from place(sori(12,6.4,6.2,4,h+2.2,9),c,0)
        yield 'ridge',block(c-6,c+6,h+6.2,h+6.7,-.2,.2)


def members():
    yield 'court',block(-44,44,-1,0,-15,75)
    yield from place(fortress(),-20,22)
    yield from terrace()
    for pivot,stock in groups():
        for role,m in stock:
            yield role,m.apply_translation(pivot)
