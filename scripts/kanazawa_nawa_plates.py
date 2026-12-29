"""python -m scripts.kanazawa_nawa_plates [--reload]"""
import sys
import numpy as np
from trimesh.geometry import align_vectors
from core.architecture.kanazawa_nawa import members, lines
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    ropes = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r in ('stay','tail'):
                ropes.append(i)
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Winter payout'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = {ids[i] for i in ropes}
        roots[:] = [r for r in roots if r not in moved]
        for k,(eye,tip) in enumerate(lines()):
            length = np.linalg.norm(tip-eye)
            pay = .46*(1-np.cos(2*np.pi*np.clip((t-k//36*.6-k%36*.18)/12,0,1)))
            for j,(role,end,factor) in enumerate([('stay',tip,1-pay),('tail',eye-[0,1,0],1+length*pay)]):
                # Align local Z with fibre, keeping the fairlead and rope diameter fixed.
                frame = align_vectors([0,0,1],(end-eye)/np.linalg.norm(end-eye))
                frame[:3,3] = eye
                nodes.append(dict(children=[ids[ropes[2*k+j]]],matrix=np.linalg.inv(frame).T.ravel().tolist()))
                nodes.append(dict(name=f'{role}{k}',children=[len(nodes)-1]))
                target = dict(node=len(nodes)-1,path='scale')
                nodes.append(dict(children=[len(nodes)-1],matrix=frame.T.ravel().tolist()))
                roots.append(len(nodes)-1)
                values = np.column_stack([np.ones((len(t),2)),factor])
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=target))
                anim['samplers'].append(dict(input=clock,output=accessor(values,'VEC3'),interpolation='LINEAR'))
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ice='498598',snow='f3ffff',pine='166255',stay='ffc54b',tail='ea7625',guide='e03c19',
                  crown='db9326',jaw='d89052',bar='872e21',cotter='299694',mat='efd896',silk='aa262d',
                  vermilion='ce3018',pillar='b13723',renji='b77e44',bank='edfaff')
    path = OUT/'kanazawa_nawa.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.29,.61,-1],[0,12,2],121,None),
             ('interior',[.42,.54,-1],[0,4,29],30,None),
             ('section',[1,.06,-.04],[0,18,5],86,None),
             ('joinery',[.51,.66,-1],[0,19,-21],4.3,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<11)&(abs(z-29)<9)&(y<6.6)&(y>1.7)&~((z<23)&(y>3))
        if i==2:
            return (abs(x)<7.6)&(roles!='ice')
        if i==3:
            keep = (abs(x)<2)&(abs(z+21)<2)&np.isin(roles,['jaw','bar','cotter','crown'])
            tri[roles=='crown'] += [0,1,0]
            tri[roles=='cotter'] += [0,.68,0]
            for s in (-1,1):
                tri[(roles=='bar')&(s*(z+21)>0)] += [0,0,s*.59]
            return keep
        return np.ones(len(x),bool)
    compare('kanazawa_nawa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
