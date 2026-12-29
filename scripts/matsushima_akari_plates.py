"""python -m scripts.matsushima_akari_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsushima_akari import members, PIVOTS, ELBOW
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        group = None
        for i,(role,m) in enumerate(members()):
            if role=='shoe':
                group = None
            if role in ('rooteye','returneye'):
                group = []
                groups.append(group)
            if group is not None:
                group.append(i)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        anim['name'] = 'Moonrise'
        roots = doc['scenes'][0]['nodes']
        moved = {ids[i] for group in groups for i in group}
        roots[:] = [i for i in roots if i not in moved]
        for i,group in enumerate(groups):
            root = np.array(PIVOTS[i//2])
            hinge = np.array(ELBOW) if i%2 else np.zeros(3)
            a = np.deg2rad(39)*np.sin(np.pi*np.clip((t-abs(root[0])/9)/18,0,1))**2
            if i%2:
                a *= -2
            data = [0*t,np.sin(a),0*t,np.cos(a)]
            nodes.append(dict(children=[ids[j] for j in group],translation=(-root-hinge).tolist()))
            if i%2:
                nodes[-2]['children'].append(len(nodes))
            else:
                roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path='rotation')))
            nodes.append(dict(children=[len(nodes)-1],translation=hinge.tolist() if i%2 else root.tolist()))
            out = accessor(np.column_stack(data),'VEC'+str(len(data)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='366777',moon='fff6cc',amber='ee8127',drift='ffd131',foot='c55123',
                  shoe='843319',pintle='292732',eye='d99326',kumiko='652821',red='ac2518')
    path = OUT/'matsushima_akari.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.44,-1],[0,8,0],104,None),
             ('interior',[.74,.32,-1],[22,2,0],26,None),
             ('section',[1,.06,0],[0,10,0],39,None),
             ('joinery',[.72,.64,-1],[11,.68,-4],2.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (x>11)&(x<31)&(z>-3.6)&(y>-.6)&(y<6)&(roles!='sea')
        if i==2:
            return (x<1)&(x>-9)&(roles!='sea')
        if i==3:
            keep = (abs(x-11)<1)&(abs(z+4)<1)&np.isin(roles,['shoe','drift','foot','pintle','rooteye'])
            tri[roles=='drift'] += [0,0,-.97]
            tri[np.isin(roles,['foot','pintle','rooteye'])] += [0,.62,0]
            return keep
        return np.ones(len(x),bool)
    compare('matsushima_akari',tri,rgb,views,filters)


if __name__=='__main__':
    main()
