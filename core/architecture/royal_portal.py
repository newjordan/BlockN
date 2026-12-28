"""Portail royal: twin jack arches, bundled jambs and the royal register."""
import numpy as np


def carve(c):
    from .cathedral import _profile_mesh
    t, z, w, h = c.t, c.front-c.t, c.n*1.23, c.h*.182
    spring = c.b + h-min(h*.5,w*.79)
    soffit = spring-t
    jamb = w/2-1.04*t
    role = 'portal_gable'
    for side in (-1,1):
        # Splayed joints fan outwards from below each door; vertical end beds.
        mid = (jamb+.42*t)/2
        low = np.linspace(.42*t,jamb,8)
        high = mid+(low-mid)*1.19
        high[[0,-1]] = low[[0,-1]]
        for i in range(7):
            poly = [(side*x,y) for x,y in ((low[i],soffit),(low[i+1],soffit),
                    (high[i+1],spring),(high[i],spring))]
            depth = (.95 if i==3 else .8)*t
            c.mesh(role,_profile_mesh(poly,depth,z=z+.45*t-depth/2),
                   register='jack', side=side, wedge=i)
        for offset,face in ((.16,1.025),(.485,.655),(.845,.285)):
            x = side*(w/2-offset*t)
            front = z-(face+.14)*t
            c.stack_member(role,x,c.b+.42*t,front,.3*t,.3*t,spring-c.b-.84*t,
                           'CYLINDER',register='colonnette',sections=12)
            for y,profile in [(c.b,((0,1),(.5,.95),(1,.6))),
                              (spring-.42*t,((0,.6),(.8,1),(1,1)))]:
                c.profiled_prism(role,x,y,front,.48*t,.48*t,.42*t,profile,True)
        # Thorns hook away from each sloping coping.
        for f in np.linspace(.09,.91,8):
            x = side*w*.7*(1-f)
            y = c.b+h*(.61+.58*f)
            p = np.array([x,y,z-.83*t])
            c.rib(role,[p+t*np.array([side*u,v,0]) for u,v in
                  [(-.1,-.12),(.23,.24),(.21,.52),(.03,.46)]],.105*t,register='crocket')
    # Through pier continues between the two skewbacks up to the panel bed.
    for bottom,top,width in [(c.b,c.b+t,.84),(c.b+t,soffit-.6*t,.58),
                             (soffit-.6*t,soffit,.92),(soffit,spring,.84)]:
        c.stack_member(role,0,bottom,z,width*t,.9*t,top-bottom,register='trumeau')
    # A projecting continuous sill tied into the blind arcade.
    y = c.h*.44-.5*t
    c.ashlar('facade_gallery',(0,y-.2*t,z+.12*t),(2*c.n,.4*t,1.3*t),register='sill')
    for i in range(9):
        king(c,(i-4)*c.n*.215,y,z+.04*t,min(c.n*.125,c.h*.013),i)
    king(c,0,spring,z-.32*t,min(w*.15,(c.b+h-spring-1.04*t)*.29),9)


def king(c,x,y,z,u,index):
    """Tapered mantle, shoulders, neck, head and three-point crown in relief."""
    role = 'facade_gallery'
    for lo,hi,width,profile in [
        (0,.92,.86,((0,1),(.1,.96),(1,.64))),
        (.92,1.56,.9,((0,.62),(.76,1),(1,.54))),
        (1.56,2.14,.51,((0,.55),(.2,.55),(.5,1),(1,.95)))]:
        c.profiled_prism(role,x,y+lo*u,z,width*u,width*u,(hi-lo)*u,profile,True)
    crown = [(-.25,0),(.25,0),(.34,.33),(.13,.17),(0,.44),(-.13,.17),(-.34,.33)]
    c.plate(role,np.array(crown)*u,.44*u,x,y+2.14*u,z,register='crown',effigy=index)
    side = (-1)**index
    c.rib(role,[[x,y+1.23*u,z],[x+side*.32*u,y+1.23*u,z-.32*u]],.11*u,register="arm")
    c.rib(role,[[x+side*.32*u,y+a*u,z-.32*u] for a in (.64,1.91)],.05*u,register='sceptre')


def clear_doors(c,boxes):
    boxes = np.asarray(boxes)
    for side in (-1,1):
        p = np.array([side*.3*c.n,c.b+.024*c.h,c.front])
        r = np.array([.12*c.n,.023*c.h,4*c.t])
        if np.any(np.all((boxes[:,0]<p+r)&(boxes[:,1]>p-r),axis=1)):
            return False
    return True
