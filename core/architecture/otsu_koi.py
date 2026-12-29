"""Ōtsu Koi — speculative Lake Biwa cascade floats. Y up, metres.
Polygonal chain action, prescribed motion; not a force simulation.
"""
from functools import partial
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from . import renritsu, yamahoko
from .hikone_kaidan import journal
from .kigumi import block
from .nagoya_hayashi import bar, rod
from .takayama_shishi import oval

SITES = [(20+10*i,4,-32+abs(i)*2) for i in range(-4,5)]
STEP = np.pi/6
P = .48
R = P/(2*np.sin(STEP/2))
H = 18*P


def sprocket(w=.06):
    yield 'shaft',extrude_profile([(-.2,-.2),(.2,-.2),(.2,.2),(w,.2),(w,.12),(-w,.12),(-w,.2),(-.2,.2)],.96).apply_translation([0,0,.2])
    yield 'key',block(-w,w,.12,.34,-.25,.25)
    arc = [(1.,0.)]
    for i in range(6):
        for a,r in [(-8,1),(-5,.844),(5,.844),(8,1)]:
            u = (i+.5)*STEP+np.radians(a)
            arc.append((r*np.cos(u),r*np.sin(u)))
    arc.append((-1.,0.))
    yield 'sun',extrude_profile(arc+[(-.2,0),(-.2,.2),(-w,.2),(-w,.34),(w,.34),(w,.2),(.2,.2),(.2,0)],.24)
    yield 'moon',extrude_profile([(x,-y) for x,y in arc]+[(-.2,0),(-.2,-.2),(.2,-.2),(.2,0)],.24)
    yield 'trunnion',rod(0,.68,1.28,.16)
    yield 'stop',rod(0,1.28,1.35,.23)


def link(i):
    yield 'link' if i%2 else 'lacquer',bar(P,-.23-.18*(i%2),.06)
    yield 'stud',rod(0,-.53 if i%12 else -.78,.14,.06)
    if i%12:
        return
    hue = 'gold' if i%24 else 'beni'
    yield oval(hue,[0,0,-.86],[.83,.34,.26])
    for s in (-1,1):
        yield oval('ink',[.53,.18*s,-1.02],[.072]*3)
        yield oval('fin',[-.87,.18*s,-.86],[.29,.19,.08])
        yield oval('fin',[-.18,.31*s,-.86],[.29,.13,.048])
    for j in range(-3,4):
        for k in range(-2,3):
            x,y = .137*j-.08,.091*k+.025*(j%2)
            z = -.86-.26*np.sqrt(1-(x/.83)**2-(y/.34)**2)
            yield oval('pearl' if (j+k)%3 else 'gold',[x,y,z],[.066,.044,.023])


def train(t,phase):
    # At handoff the next tooth takes over at -15 degrees. Both
    # straight runs breathe laterally together; their pitch stays fixed.
    q = 4.8*t+phase
    whole = np.floor(q).astype(int)
    u = (q-whole-.5)*STEP
    k = (np.arange(48)[:,None]+whole)%48
    a = u+STEP*(np.clip(k-18,0,6)+np.maximum(k-42,0))
    y = P*(np.clip(k,0,18)-np.clip(k-24,0,18))
    return np.stack((R*np.cos(a),y+R*np.sin(a),0*y),axis=-1), (q-1)*STEP


def groups(t):
    for j,site in enumerate(SITES):
        points,angle = train(t,3*j)
        for h in (0,H):
            yield np.broadcast_to(np.add(site,[0,h,0]),(len(t),3)),angle,sprocket
        for i,p in enumerate(points):
            dx,dy,_ = (points[(i+1)%48]-p).T
            yield p+site,np.unwrap(np.arctan2(dy,dx)),partial(link,i)


def moving():
    for pos,a,parts in groups(np.zeros(1)):
        turn = trimesh.transformations.rotation_matrix(a[0],[0,0,1])
        for role,m in parts():
            yield role,m.apply_transform(turn).apply_translation(pos[0])


def cascade(j):
    for role,m in yamahoko.float_frame('indigo' if j%2 else 'beni'):
        yield role,m.apply_translation([0,-4,4.1])
    for s in (-1,1):
        yield 'runner',block(s*1.18-.15,s*1.18+.15,-2.82,-2.48,-.7,.5)
        yield 'post',block(s*1.18-.14,s*1.18+.14,-2.48,H+.64,.8,1.08)
        for h in (0,H):
            yield 'lintel',block(*sorted([s*.36,s*1.04]),h-.16,h+.16,.8,1.08)
        for i in range(34):
            y = i*.32-1.8
            yield oval('lantern',[s*1.47,y,.92],[.16,.16,.16])
    for h in (0,H):
        m = journal(.76,1.16,.164,.36)
        m.vertices[:] = m.vertices[:,[1,2,0]]
        yield 'pillow',m
    yield 'crown',block(-1.7,1.7,H+.64,H+.94,.68,1.23)
    for i in range(-18,19):
        x = i*.084
        for l in range(34):
            y = -2.28+l*.32+.1*np.sin(i+l*.4)
            if abs(x)<.35 and min(abs(y+.135),abs(y+.135-H))<.48:
                continue
            yield ('foam','blue','azure','blue')[(i+l//4)%4],block(x-.041,x+.041,y,y+.27,.43,.49)


def members():
    yield from renritsu.members()
    yield 'quay',block(-28,68,-.6,0,-36,-12)
    yield 'lake',block(-50,82,-.8,-.44,-57,-36)
    for j,p in enumerate(SITES):
        for role,m in cascade(j):
            yield role,m.apply_translation(p)
    yield from moving()
