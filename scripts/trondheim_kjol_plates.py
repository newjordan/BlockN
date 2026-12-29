"""python -m scripts.trondheim_kjol_plates [--reload]"""
import sys
import numpy as np
from core.architecture.trondheim_kjol import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(port='c75624',starboard='148b81',trenail='ffbf22',tar='243745',
                  sea='167071',pine='4a8983',mast='822919',red='aa3216',gold='ffc442',
                  lamp='ffac29',blue='207999',amber='ffce69',boss='f59823',floor='be8757',
                  tie='914122',knee='c56025',scissor='d89953',seat='8e4124',back='642d1b')
    path = OUT/'trondheim_kjol.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.33,.72,-1],[0,22,0],135,None),
             ('interior',[.52,.42,-1],[0,12,-33],34,None),
             ('section',[0,0,-1],[0,12,-30],27,None),
             ('joinery',[.24,.56,-1],[0,23.65,-30],6.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<8.2)&(z>-42.6)&(z<-23)&(y<25)&~np.isin(roles,['sea','pine','tar'])&((x<7)|~np.isin(roles,["board","sill","amber","blue","rail"]))
        if i==2:
            return (abs(x)<8.2)&(z>-30.65)&(z<-27.7)
        if i==3:
            keep = (abs(x)<8.2)&(abs(z+30)<.5)&np.isin(roles,['port','starboard','trenail'])
            for role,dy in [('port',-.55),('starboard',.35),('trenail',1.75)]:
                tri[keep&(roles==role),:,1] += dy
            return keep
        return np.ones(len(x),bool)
    compare('trondheim_kjol',tri,rgb,views,filters)


if __name__=='__main__':
    main()
