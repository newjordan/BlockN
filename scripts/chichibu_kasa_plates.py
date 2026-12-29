"""python -m scripts.chichibu_kasa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chichibu_kasa import members, crown, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members,emission={"light":[1,.43,.09]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Lantern ascent'
        t = np.linspace(0,10,481)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        top = len(list(crown('ruby')))+2
        start = len(ids)-(top+2)*len(SITES)
        for j in range(len(SITES)):
            parent = len(nodes)
            roots.append(parent)
            for stage,count in enumerate((2,top)):
                children = [ids[i] for i in range(start,start+count)]
                moved.update(children)
                start += count
                if stage==0:
                    children.append(parent+1)
                nodes.append(dict(children=children))
                u = np.clip((5-abs(t-5)-abs(j-5)*.28-stage*1.6)/2,0,1)
                lift = 1.5*(1-np.cos(np.pi*u))
                data = np.column_stack((0*t,lift,0*t))
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=parent+stage,path='translation')))
                anim['samplers'].append(dict(input=clock,output=accessor(data,'VEC3'),interpolation='LINEAR'))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(night='252239',case='914025',slide='d89145',staff='f8cc86',longdog='28b99f',
                  shortdog='de2839',ruby='c71237',jade='138a89',violet='673487',gold='ffb833',
                  light='ffeb98',ivory='fff4d3',boss='241323')
    path = OUT/'chichibu_kasa.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.39,-1],[0,7,2],163,None),
             ('interior',[.62,.34,-1],[0,5.6,-14],15,(0,.02)),
             ('section',[-1,.04,0],[0,11,2],54,(0,.01)),
             ('joinery',[.53,.34,-1],[0,6,-14],10,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<5)&(abs(z+14)<5)
        if i==2:
            return abs(x)<4.4
        if i==3:
            keep = (abs(x)<1)&(abs(z+14)<1)&np.isin(roles,['case','slide','staff','longdog','shortdog'])
            for role,d in [('case',-2.5),('staff',2.5),('shortdog',2.5)]:
                tri[keep&(roles==role),:,0] += d
            tri[keep&(roles=='shortdog'),:,2] -= 1.1
            return keep
        return np.ones(len(x),bool)
    compare('chichibu_kasa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
