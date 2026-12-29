"""python -m scripts.owari_toki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.owari_toki import members
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    hands,groups = [],[]
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='hand':
                hands.append(i)
            if role=='yoke':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield role,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Twelve hours'
        t = np.linspace(0,24,385)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        def channel(parent,data,mode):
            out = accessor(data,'VEC4' if mode=='rotation' else 'VEC3')
            anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=mode)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            roots.append(len(nodes))
            nodes.append(parent)
        for j,i in enumerate(hands):
            roots.remove(ids[i])
            nodes.append(dict(children=[ids[i]],translation=[0,-33.5,0]))
            a = -np.pi*t/24
            data = np.column_stack([np.sin(a)*np.sin(j*np.pi/2),t*0,-np.sin(a)*np.cos(j*np.pi/2),np.cos(a)])
            channel(dict(name=f'dial-{j}',children=[len(nodes)-1],translation=[0,33.5,0]),data,'rotation')
        for j,g in enumerate(groups):
            children = [ids[i] for i in g]
            moved = set(children)
            roots[:] = [r for r in roots if r not in moved]
            dy = -4*np.sin(np.clip(t/2-j,0,1)*np.pi)**2
            channel(dict(name=f'hour-{j+1}',children=children),np.column_stack([t*0,dy,t*0]),'translation')
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='69645b',fork='cf6333',key='592223',yoke='e49a46',guide='60291b',red='b62815',
                  gold='ffba37',dial='183453',hand='fff0bb',bronze='448978',stud='efac43',rib='ec9b33',
                  indigo='254671',pine='187364',plum='852755',rice='f8db99',kawara='394862')
    path = OUT/'owari_toki.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.46,-1],[0,16,0],110,None),
             ('interior',[.18,.12,-1],[0,27,-9],26,None),
             ('section',[1,.08,-.04],[0,27,0],65,None),
             ('joinery',[.66,.76,-1],[0,26.93,-9],6.1,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<10)&(z< -7)&(z>-12)&(y>15.45)|(roles=="board")
        if i==2:
            return (x<0)&(x>-16)&(abs(z)<16)&(roles!='court')
        if i==3:
            keep = (abs(x)<2.3)&(abs(z+9)<.6)&np.isin(roles,['fork','key','yoke'])
            for role in ("fork","key"):
                mask = roles==role
                tri[mask,:,0] += .81*np.sign(x[mask,None])
            tri[roles=='key'] += [0,1.12,0]
            return keep
        return np.ones(len(x),bool)
    compare('owari_toki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
