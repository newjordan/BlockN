"""python -m scripts.uji_furui_plates [--reload]"""
import sys
import numpy as np
from core.architecture.uji_furui import members, BAYS
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='bearing' and (not groups or groups[-1][-1][1]=='weft'):
                groups.append([])
            if groups:
                groups[-1].append((i,role))
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Tea wave'
        t = np.linspace(0,8,193)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for j,(group,pivot) in enumerate(zip(groups,BAYS,strict=True)):
            children = [ids[i] for i,_ in group]
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (np.array(mat[12:15])-pivot).tolist()
            h = np.radians(7)*np.sin(t*np.pi+j*np.pi/4)
            q = np.column_stack((0*t,0*t,np.sin(h),np.cos(h)))
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            nodes.append(dict(children=children,translation=pivot,rotation=q[0].tolist()))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='928364',river='378b9c',tea='4c7838',jade='6b993d',bud='8ea945',
                  cheek='ba3823',neck='ba3823',bridge='a84126',axle='ffc536',bearing='198787',
                  hanger='188986',rim='d43919',bamboo='ffce77',weft='e5993b',gilt='ffbe37',
                  paper='fff2db',column='ba3424',masu='e28b33',keta='ba3023')
    path = OUT/'uji_furui.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.43,.52,-1],[0,13,11],135,None),
             ('interior',[.52,.48,-1],[-8,4,-18],26,(2,-23)),
             ('section',[-.1,.12,-1],[-8,5,-18],16,(2,-18)),
             ('joinery',[.78,.38,-1],[-8,6.35,-21.2],4.7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x+8)<21)&(abs(z+18)<8)&(y<9)
        if i==2:
            return (abs(x+8)<9)&(abs(z+18)<6)&(y<10)
        if i==3:
            keep = (abs(x+8)<1.5)&(abs(z+21.2)<1)&(y>4.7)&np.isin(roles,['cheek','neck','bridge','axle','bearing','hanger'])
            tri[keep&(z<-21.38)&np.isin(roles,['cheek','neck']),:,2] -= .85
            tri[keep&(roles=='axle'),:,2] -= 1.78
            tri[keep&(roles=='bridge'),:,1] += .24
            return keep
        return y>-5
    compare('uji_furui',tri,rgb,views,filters)


if __name__=='__main__':
    main()
