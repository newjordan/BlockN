"""python -m scripts.kaifeng_deng_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kaifeng_deng import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    export(path,members,emission={'silk':[1,.16,.025],'amber':[1,.54,.08]})
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Nest the festival lights'
        roots = doc['scenes'][0]['nodes']
        t = np.linspace(0,8,193)
        clock = accessor(t[:,None],'SCALAR')
        stroke = 8*np.sin(t*np.pi/8)**2
        moved = set()
        for delta in (np.maximum(0,stroke-4),stroke):
            out = accessor(np.column_stack([0*t,-delta,0*t]),'VEC3')
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
        stage = None
        for i in sorted(ids):
            role = nodes[ids[i]]['name'].split('.')[1]
            if role in ('plinth','standard'):
                stage = None
            if role in ('shuttle','runner') and stage!=role:
                stage = role
                roots.append(len(nodes))
                anim['channels'].append(dict(sampler=int(role=='runner'),target=dict(node=len(nodes),path='translation')))
                nodes.append(dict(name=role+str(i),children=[]))
            if stage:
                nodes[-1]['children'].append(ids[i])
                moved.add(ids[i])
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='777976',plinth='c9bda7',mast='be2819',tie='952817',gong='087e80',
                  dou='eba735',arm='be361a',kawara='d99327',purlin='135d60',silk='ff5220',
                  amber='ffcd50',gold='ffd548',band='194c55',rail='da3519',picket='b7311c',
                  standard='b43a1a',shuttle='ffc451',runner='12898a',deck='986247')
    path = OUT/'kaifeng_deng.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.25,.36,-1],[0,33,-10],165,None),
             ('interior',[.45,.35,-1],[0,4,1],31,None),
             ('section',[1,0,0],[0,39,0],86,None),
             ('joinery',[.43,4,1],[0,57,4.95],4.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<15)&((z>-4)|(roles=="deck"))&(abs(z)<15)&(roles!="kawara")&(y>-.36)&(tri[:,:,1].max(1)<8.6)
        if i==2:
            return (tri[:,:,0].min(1)<1)&(tri[:,:,0].max(1)>-1)&(abs(z)<16)
        if i==3:
            keep = (abs(x)<.41)&(z>3)&np.isin(roles,['standard','shuttle','runner'])&(y>53)
            tri[roles=='shuttle'] += [0,-4,.55]
            tri[roles=='runner'] += [0,-8,1.1]
            return keep
        return np.ones(len(x),bool)
    compare('kaifeng_deng',tri,rgb,views,filters)


if __name__=='__main__':
    main()
