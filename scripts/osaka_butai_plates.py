"""python -m scripts.osaka_butai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.osaka_butai import members, FLEET, STATIONS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    wings = []
    def stream():
        count = 0
        active = False
        for i,(role,m) in enumerate(members()):
            if role=='keel':
                active = False
            if role=='spindle':
                if count%len(STATIONS)==0:
                    wing, lamps = [], []
                    wings.append((wing,lamps))
                count += 1
                active = True
                group = wing
            if active and role not in ('spindle','cap','cheek'):
                if role=='cord':
                    group = lamps
                group.append(i)
                if role=='silk' and len(lamps)==4*len(STATIONS):
                    active = False
            yield role,m
    export(path,stream,emission={'paper':[1,.38,.08],'lamp':[1,.15,.02]})

    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,2*np.pi,601)
        clock = accessor((t*10/np.pi)[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        def add(name,indices,origin,offset,a):
            children = [ids[j] for j in indices]
            moved.update(children)
            for j in children:
                mat = nodes[j]['matrix']
                mat[12:15] = (mat[12:15]-origin).tolist()
            q = np.column_stack([0*t,0*t,np.sin(a/2),np.cos(a/2)])
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            nodes.append(dict(name=name,children=children,translation=offset.tolist()))
            return len(nodes)-1
        for k,(wing,lamps) in enumerate(wings):
            x,z,n = FLEET[k//2]
            s = (-1,1)[k%2]
            pivot = np.array([x+s*7.25,1.06,z])
            arm = np.array([s*4.88,-.16,0])
            a = s*np.radians(82)*np.sin(t/2)**(2*n)
            child = add(f'Lanterns {k}',lamps,pivot+arm,arm,-a)
            root = add(f'Apron {k}',wing,pivot,pivot,a)
            nodes[root]['children'].append(child)
            roots.append(root)
        roots[:] = [j for j in roots if j not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='186679',pine='207454',cedar='e6b679',screen='ffe6b7',lamp='df2817',cream='fff4cd',
                  paper='ffac33',gilt='ffc847',gold='ffb827',fascia='be2223',silk='e02124',hashira='a62b1e',
                  cheek='c56c31',knuckle='199890',spindle='ffbd29',cap='342841',hull='46242b')
    path = OUT/'osaka_butai.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,r = reload(path)
    views = [('exterior',[.34,.58,-1],[0,9,16],154,None),
             ('interior',[.62,.55,-1],[0,3,0],32,None),
             ('section',[.02,.055,-1],[0,11,0],39,None),
             ('joinery',[.65,.64,-1],[7.25,1.25,0],2.45,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<13)&(abs(z)<8.6)&(y<7.3)&(r!='water')&~np.isin(r,['kawara','rafter'])
        if i==2:
            return (abs(x)<13)&(tri[:,:,2].min(1)<.51)&(tri[:,:,2].max(1)>-.51)&(r!='water')
        if i==3:
            keep = (abs(x-7.25)<.65)&(abs(z)<.5)&np.isin(r,'cheek knuckle spindle cap'.split())
            tri[r=='knuckle'] += [0,.57,0]
            tri[r=='spindle'] += [0,0,-.57]
            tri[r=='cap',:,2] += np.sign(z[r=='cap'])[:,None]*.28
            return keep
        return np.ones(len(x),bool)
    compare('osaka_butai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
