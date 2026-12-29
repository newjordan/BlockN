"""python -m scripts.otsu_matsuri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.otsu_matsuri import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='knuckle':
                start,p = i,m.bounds.mean(0)
            if role=='wrist':
                split,q = i,m.bounds.mean(0)
            if role=='mouth':
                groups.append((start,split,i+1,p,q))
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Seven bows'
        t = np.linspace(0,12,193)
        clock = accessor(t[:,None],'SCALAR')
        zero = np.zeros_like(t)
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for j,(start,split,end,p,q) in enumerate(groups):
            a = .58*(1-np.cos(t*np.pi/6))*(.8+.2*np.cos(t*np.pi/3-j*np.pi/3))
            for lo,hi,pivot,direction in [(split,end,q,-1),(start,split,p,1)]:
                children = [ids[i] for i in range(lo,hi)]
                moved.update(children)
                for i in children:
                    mat = nodes[i]['matrix']
                    mat[12:15] = (mat[12:15]-pivot).tolist()
                spin = accessor(np.column_stack([direction*np.sin(a/2),zero,zero,np.cos(a/2)]),'VEC4')
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='rotation')))
                anim['samplers'].append(dict(input=clock,output=spin,interpolation='LINEAR'))
                if direction==1:
                    children.append(len(nodes)-1)
                    roots.append(len(nodes))
                nodes.append(dict(children=children,translation=(p if direction==1 else q-p).tolist()))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)
    print(len(groups),'bridges')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='a1a69a',indigo='31487c',jade='19746b',lip='bb281e',mouth='bb281e',gold='ffc04a',
                  mast='963121',pillar='bd4123',mask='fff1dd',eye='1e1918',hat='262636',
                  lamp='ffda84',rail='ef4524',knuckle='ab3924',axle='ddae68',tang='ddae68',
                  cheek='794227',hijiki='af3220',masu='ffcc78',taruki='cc703a')
    path = OUT/'otsu_matsuri.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.66,-1],[0,17,-11],192,None),
             ('interior',[.45,.24,-1],[0,22,-7],34,None),
             ('section',[1,.03,-.05],[0,23,-4],51,None),
             ('joinery',[1,.66,-1],[1,19,-10],5.9,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<12)&(y<29)&~np.isin(roles,['kawara','taruki','fascia','renji'])
        if i==2:
            return (x<.3)&(x>-7)
        if i==3:
            keep = (abs(x)<2.5)&(z<-9)&(z>-11)&np.isin(roles,['axle','knuckle','cheek','tang','kusabi'])
            tri[roles=='knuckle'] += [0,1.37,0]
            tri[(roles=='cheek')&(x>0)] += [1.1,0,0]
            tri[(roles=='kusabi')&(x>0)] += [0,1,0]
            return keep
        return np.ones(len(x),bool)
    compare('otsu_matsuri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
