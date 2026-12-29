"""python -m scripts.toyama_tansu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toyama_tansu import members, stroke, BANKS, ROWS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='shuttle' and (not groups or len(groups[-1])>2):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        time = np.linspace(0,12,289)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==len(BANKS)*ROWS
        anim['name'] = 'Dispense'
        for j,g in enumerate(groups):
            d = stroke(*divmod(j,ROWS),time)
            out = accessor(np.column_stack([0*d,0*d,d[0]-d]),'VEC3')
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            children = [ids[n] for n in g]
            moved.update(children)
            parent = len(nodes)
            roots.append(parent)
            for parts in (children[:2]+[parent+1],children[2:]):
                anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path='translation')))
                nodes.append(dict(children=parts,translation=[0,0,0]))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='ceb38e',bed='97451e',shuttle='ecaa37',shoe='228184',lacquer='a32218',
                  paper='fff3cc',leaf='659941',root='b04421',ochre='e9ad22',indigo='284869',
                  divider='edbf79',gold='ffbc23',pull='372523',lotus='aaa496',soseki='837966')
    path = OUT/'toyama_tansu.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.29,.46,-1],[0,11,8],135,None),
             ('interior',[-.55,.42,-1],[0,8,0],52,(2,-7.9)),
             ('section',[-1,.22,-.18],[5,3.8,-10],11,(0,5.36)),
             ('joinery',[.42,.34,-1],[6,.62,-10.4],4.1,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<20)&(abs(z)<15)&(y<19)&~np.isin(roles,['kawara','rail','baluster'])
        if i==2:
            return (abs(x-5)<1.59)&(z<-7.9)&(roles!='court')
        if i==3:
            keep = (abs(x-6)<.2)&(y<1)&np.isin(roles,['bed','shuttle','shoe'])
            for r,h in [('shoe',.52),('bed',-.52)]:
                tri[keep&(roles==r),:,1] += h
            return keep
        return y>-2
    compare('toyama_tansu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
