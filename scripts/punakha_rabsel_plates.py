"""python -m scripts.punakha_rabsel_plates [--reload]"""
import sys
import numpy as np
from core.architecture.punakha_rabsel import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(root='c66a33',slide='edaa4f',snout='b74121',drift='1ad7c8',deck='c67334',
                  gold='ffcc55',jade='178b81',jamb='862923',lacquer='b4311c',vermilion='ac3320',
                  river='448896',shake='685045',tie='df9244',beam='ae5029',mast='d47037')
    name = 'punakha_rabsel'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.52,.49,-1],[0,15,0],138,None),
             ('interior',[.76,.63,-1],[0,12,-16],11,None),
             ('section',[0,0,-1],[0,25,0],60,None),
             ('joinery',[1,.57,-.72],[1,11.46,-18.28],4.6,None)]
    def filters(i):
        if i==3:
            mask = np.isin(r,['root','slide','snout','drift'])&(abs(x-1)<.5)&(z<-15)&(abs(y-11)<1.2)
            tri[r=='slide',:,1] += .85
            tri[r=='snout',:,1] += 1.7
            tri[(r=='drift')&(y<10.7),:,1] += .42
            tri[(r=='drift')&(y>10.7),:,1] += 1.27
            tri[r=='drift',:,0] += .65
            return mask
        if i==2:
            return (tri[:,:,2].min(1)<=1.44)&(tri[:,:,2].max(1)>=-1.44)&(abs(x)<23)&(r!="river")
        if i==1:
            return (x<4.4)&(z>-20.5)&(y<14.4)&((z<-6)|np.isin(r,['board','tie']))&((x<0)|(z>-18)|(y<11.5))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
