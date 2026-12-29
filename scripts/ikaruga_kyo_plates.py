"""python -m scripts.ikaruga_kyo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ikaruga_kyo import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='pin':
                p = m.bounds.mean(0)
            if role=='barrel':
                start = i
            if role=='handle':
                groups.append((start,i+1,p))
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Copying wave'
        t = np.linspace(0,8,129)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for start,end,p in groups:
            children = [ids[i] for i in range(start,end)]
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            a = .56*np.sin(np.pi*np.clip((t-1-p[2]/32)/6,0,1))**2
            q = np.zeros((len(t),4))
            q[:,2] = -np.sign(p[0])*np.sin(a)
            q[:,3] = np.cos(a)
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=p.tolist()))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)
    print(len(groups),'presses')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gravel='aaa48d',plinth='847970',indigo='243879',pillar='b43119',hijiki='b43e20',
                  masu='eab356',paper='fff5de',washi='fffcde',lever='bf642a',cleat='6f3423',cotter='ffbc38',
                  table='bf8850',platen='e8ad64',handle='be2517',barrel='813925',pin='ffc975')
    path = OUT/'ikaruga_kyo.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.82,-1],[0,9,-3],186,None),
             ('interior',[-1,.57,-.72],[44,3,-6],22,None),
             ('section',[1,.04,-.05],[0,16,30],65,None),
             ('joinery',[-.6,.8,-1],[43.8,2.36,-6],5.3,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (x>36)&(x<51)&(abs(z+6)<8)&(y<6.7)&(roles!='indigo')
        if i==2:
            return (x<.2)&(x>-10)&(z>2)&(z<54)
        if i==3:
            keep = (x>41)&(x<47)&(abs(z+6)<2)&np.isin(roles,['platen','lever','cleat','cotter','barrel','handle','pin'])
            tri[roles=='cotter'] += [0,.43,-.59]
            tri[roles=='platen'] -= [0,.5,0]
            tri[roles=='cleat'] += [0,.82,0]
            return keep
        return np.ones(len(x),bool)
    compare('ikaruga_kyo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
