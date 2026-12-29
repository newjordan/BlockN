"""python -m scripts.jinju_yudeung_plates [--reload]"""
import sys
import numpy as np
from core.architecture.jinju_yudeung import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='39718a',pile='963929',boom='ed9545',peg='147876',hull='bc2a19',
                  keel='532e22',mast='c8321b',tie='1c7364',gong='16968a',dou='ffc758',
                  arm='bf3622',kawara='344964',purlin='126051',silk='ff502b',amber='ffcb45',
                  gold='ffcd44',deck='ae7244',rail='238c76',picket='c83923',rope='efd492',spoke='cd4527',frame='e6a341',hub='188b89')
    path = OUT/'jinju_yudeung.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'silk':[1,.12,.03],'amber':[1,.55,.08]})
    tri,rgb,roles = reload(path)
    views = [('exterior',[.24,.34,1],[0,28,-15],224,None),
             ('interior',[.32,.36,1],[0,15,0],34,None),
             ('section',[1,0,0],[0,35,0],78,None),
             ('joinery',[.86,.8,-1],[2.7,8,12],5.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<16)&(abs(z)<16)&((z+.41421356*x<0)|(roles=='deck'))&~np.isin(roles,['kawara','gold'])&(y>9.49)&(y<19.84)
        if i==2:
            return (tri[:,:,0].min(1)<3.3)&(tri[:,:,0].max(1)>-3.3)&(abs(z)<20)&(roles!='river')
        if i==3:
            keep = (abs(x-2.7)<.86)&(z>10)&(z<18)&np.isin(roles,['pile','boom','peg'])&(y<10)
            tri[roles=='boom'] += [0,0,1.95]
            tri[roles=='peg'] += [1.7,0,0]
            return keep
        return np.ones(len(x),bool)
    compare('jinju_yudeung',tri,rgb,views,filters)


if __name__=='__main__':
    main()
