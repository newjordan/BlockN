"""Awa Chōchin — imagined night-dance beacons. Metres Y up, prescribed spin."""
import numpy as np
from .garan import place
from .kigumi import block, solid, sori, tokyo, wedged_bent, _U, _V, _W
from .mino import sleeve
from .woolhall import cut_stock

TOWERS = ((0,5),(-19,2),(19,2))


def stock(w=.06):
    """Hinoki thrust block; crossed pegs at separate heights lock the spindle."""
    a = [-.84,-.24,-w,w,.24,.84]
    b = [0,.22-w,.22+w,.58-w,.58+w,.8]
    def solid_cell(i,j,k):
        return not ((j==1 and k==2) or (j==3 and i==2))
    yield 'collar',cut_stock(a,b,a,lambda i,j,k:
        (i in (0,4) or k in (0,4)) and solid_cell(i,j,k))
    yield 'spindle',cut_stock(a[1:-1],b+[6.5],a[1:-1],lambda i,j,k:solid_cell(i+1,j,k+1))
    yield 'low',block(-1,1,b[1],b[2],-w,w)
    yield 'high',block(-w,w,b[3],b[4],-1,1)


def hoop(y,h,r,R,square=False):
    m = sleeve(h,r,R,square)
    m.vertices[:] = m.vertices[:,[2,0,1]]
    return m.apply_translation([0,y+h/2,0])


def cage():
    yield 'shoe',hoop(.8,.2,.4,2.55)
    yield 'lid',hoop(6,.2,.4,2.55)
    # Paper gores follow a bowed meridian. Separate bamboo hoops bind each fold.
    for j in range(20):
        h = j+_V
        radius = 2.5+1.08*np.sin(h*np.pi/20)
        for k in range(48):
            t = (k+_W)*np.pi/24
            r = radius+.036*_U
            wave = (j+2*abs(k%12-6))%14
            dye = 'indigo' if wave<3 else 'poppy' if wave<7 else 'paper'
            yield dye,solid(np.column_stack((r*np.cos(t),1+h/4,r*np.sin(t))))
        if j:
            r = 2.536+1.08*np.sin(j*np.pi/20)
            band = hoop(1+j/4,.04,r,r+.039)
            upper = band.vertices[:,1]>1.02+j/4
            dr = .16*1.08*(np.sin((j+1)*np.pi/20)-np.sin(j*np.pi/20))
            band.vertices[upper] *= [1+dr/r,1,1+dr/r]
            yield "rib",band
    for k in range(12):
        t = np.pi*k/6
        yield 'stay',block(-.05,.05,1,6,-.05,.05).apply_translation([2.35*np.cos(t),0,2.35*np.sin(t)])


def pivots():
    for x,n in TOWERS:
        for j in range(n):
            yield n-j,np.array([x,9*j,0]),np.array([0,(-1)**(j+(x<0)),0])


def stroke(time,index):
    turns = 1+index%2
    return turns*(np.pi*time/4-.32*np.sin(np.pi*time/2))


def moving():
    pattern = list(cage())
    for _,p,_ in pivots():
        for r,m in pattern:
            yield r,m.copy().apply_translation(p)


def stage(top):
    yield from stock()
    yield 'journal',hoop(.8,5.7,.24,.39,True)
    for i in range(44):
        yield 'board',block(-5.5+i/4,-5.25+i/4,-.3,0,-5.5,5.5)
    for z in (-5,5):
        yield from wedged_bent(5,z,0,7.95)
        for x in range(-5,6,2):
            yield from tokyo(x,7.95,z,z/5)
    for turn in range(4):
        def face():
            yield 'beam',block(-4.8,4.8,7.62,7.95,-5.24,-4.76)
            yield 'plate',block(-5.25,5.25,8.59,8.7,-5.24,-4.76)
            for i in range(-19,20):
                yield 'renji',block(i/4-.04,i/4+.04,0,.94,-5.12,-5)
            yield 'rail',block(-4.8,4.8,.94,1.08,-5.16,-4.96)
        yield from place(face(),0,0,turn)
    for x in range(-4,5):
        yield 'joist',block(x-.12,x+.12,8.33,8.7,-5,5)
    yield from sori(8,8,7.65 if top else 2.55,4.7 if top else 1.42,7.28,12 if top else 7)
    if top:
        yield 'spire',block(-.35,.35,8.7,15,-.35,.35)
        for j in range(8):
            yield 'gilt',hoop(12.2+.32*j,.12,.35,1.12-.08*j,True)


def members():
    yield 'court',block(-30,30,-1,-.3,-11,11)
    for rank,p,_ in pivots():
        for r,m in stage(rank==1):
            yield r,m.apply_translation(p)
    yield from moving()
