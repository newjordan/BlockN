"""python -m scripts.toraja_rambu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toraja_rambu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sunrise='ed984e',sunset='39978d',pin='ffbe19',ridge='aa3827',pile='87361c',
                  ivory='fff1c7',lacquer='c32813',coal='251822',ochre='ffad1f',cuff='e98526',
                  thatch='563635',reed='825136',rafter='d88440',dais='bc4a25',tie='d98f45')
    path = OUT/'toraja_rambu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.62,.62,1],[0,21,-12],217,None),
             ('interior',[.54,.35,1],[0,18,0],53,None),
             ('section',[0,0,1],[0,17,0],44,None),
             ('joinery',[.65,.39,1],[0,32.45,0],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<16)&(abs(tri[:,:,2]).max(1)<12.5)&((z<0)|~np.isin(roles,['thatch','reed','rattan']))
        if i==2:
            return (abs(x)<16)&(abs(z)<1.99)
        if i==3:
            keep = (abs(z)<.8)&np.isin(roles,['sunrise','sunset','ridge','pin'])
            tri[keep&(roles=='sunset')] += [0,0,1]
            tri[keep&(roles=='sunrise')] -= [0,0,.48]
            tri[keep&(roles=='pin')] += [0,0,2.5]
            tri[keep&(roles=='ridge')] += [0,.53,0]
            rgb[keep] *= 1.26
            return keep
        return np.ones(len(x),bool)
    compare('toraja_rambu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
