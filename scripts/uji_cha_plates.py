"""python -m scripts.uji_cha_plates [--reload]"""
import sys
import numpy as np
from core.architecture.uji_cha import members, THROW
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def mechanism(doc,nodes,ids,anim,accessor):
    anim['name'] = 'Ventilate tea'
    t = np.linspace(0,6,145)
    a = .67*(1-np.cos(t*np.pi/3))
    zero = np.zeros_like(a)
    clock = accessor(t[:,None],'SCALAR')
    for data,kind in [([np.sin(a/2),zero,zero,np.cos(a/2)],'VEC4'),
                      ([zero,THROW*np.sin(a),THROW*(1-np.cos(a))],'VEC3')]:
        out = accessor(np.column_stack(data),kind)
        anim['samplers'].append(dict(input=clock,output=out,interpolation='STEP'))
    roots = doc['scenes'][0]['nodes']
    moved = set()
    def group(children,index,origin):
        path = ['rotation','translation'][index]
        for j in children:
            mat = nodes[j]['matrix']
            mat[12:15] = (mat[12:15]-origin).tolist()
        moved.update(children)
        roots.append(len(nodes))
        anim['channels'].append(dict(sampler=index,target=dict(node=len(nodes),path=path)))
        nodes.append(dict(name=path+str(len(nodes)),children=children,translation=origin.tolist()))
    rail = []
    for i in sorted(ids):
        if nodes[ids[i]]['name'].split('.')[1]=='vane':
            pivot = np.array(nodes[ids[i+1]]['matrix'][12:15])+[2.54,0,0]
            group([ids[j] for j in range(i,i+6)],0,pivot)
            rail.append(ids[i+8])
            if len(rail)==7:
                group(rail,1,np.zeros(3))
                rail = []
    assert not rail
    roots[:] = [i for i in roots if i not in moved]


def build(path):
    export(path,members)
    rig(path,mechanism)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(terrace='84918a',vane='e8b762',boss='b53d22',eye='c95124',web='ba4029',
                  pin='ffcb25',draw='148980',right='97471a',left='97471a',axle='502621',
                  tray='ddb464',tea='72923e',post='922515',renji='e8c171',hijiki='ab3015')
    path = OUT/'uji_cha.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.35,.43,-1],[0,19,10],222,None),
             ('interior',[.55,.42,-1],[0,21,0],34,None),
             ('section',[1,.05,-.1],[0,23,0],51,None),
             ('joinery',[.54,.34,-1],[5.27,19.8,-9.2],1.65,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<10)&(z>-8)&(y>18)&(y<24)
        if i==2:
            return (x<=.3)&(x>-16)&(abs(z)<13)
        if i==3:
            keep = (x>1)&(x<6)&(abs(y-19.8)<.31)&(z<-8)&np.isin(roles,'vane axle boss web eye pin draw right'.split())
            tri[roles=='draw'] += [.32,0,0]
            tri[roles=='pin'] += [.55,0,0]
            tri[roles=='right'] -= [.21,0,0]
            tri[roles=='vane'] -= [.4,0,0]
            return keep
        return np.ones(len(x),bool)
    compare('uji_cha',tri,rgb,views,filters)


if __name__=='__main__':
    main()
