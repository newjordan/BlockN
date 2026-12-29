"""python -m scripts.zhaoxing_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zhaoxing import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(column='94422c',rail='dd822f',shuttle='17b3a4',red='cd3021',gold='ffc151',
                  band='c63a24',screen='e99a3b',ring='953c25',hide='ffe3ac',stave='ba2625',
                  court='a79d91',bench='db7a33',plate='b43221',shoe='726865')
    path = OUT/'zhaoxing.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.17,.34,-1],[0,18,-5],78,None),
             ('interior',[.5,.32,-1],[0,5,0],17,(2,-3)),
             ('section',[0,0,-1],[0,21,0],55,(2,-1.7)),
             ('joinery',[.6,.48,-1],[0,8.4,0],11,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            tri[r=='column',:,1] = np.minimum(tri[r=='column',:,1],9.2)
            return (abs(x)<11)&((r=='column')|np.isin(r,['plate','shoe','post','foot','bench','board','ishi','rail','shuttle','carrier','hanger','lug','yoke','hide','stave','court'])&(y<9.2)|((r=='red')|(r=='gold'))&(y<8.84))
        if i==2:
            return (abs(x)<11)&(r!='court')
        if i==3:
            keep = (abs(x)<5)&((r=='column')|((y<10)&np.isin(r,['rail','shuttle'])))
            tri[r=='column',:,1] = np.clip(tri[r=='column',:,1],6.7,10)
            tri[r=='shuttle'] += [0,0,-2.85]
            return keep
        return np.ones(len(x),bool)
    compare('zhaoxing',tri,rgb,views,filters)


if __name__=='__main__':
    main()
