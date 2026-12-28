"""python -m scripts.kalota_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kalota import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(green="789352",ash="53627c",slate="36465c",smoke="627693",gold="ffca30",peg="ff9923",bronze="efaf52",rail="ad4933",spindle="e1b279",clad="956044",eye="268f95",east="bc6948",west="bc6948",valance="efce95")
    path = OUT/"kalota.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.38,-1],[0,25,0],71,None),
             ('interior',[.45,.32,-1],[0,27.5,2],19,(2,-1.7)),
             ('section',[0,0,-1],[0,28,0],65,(2,0)),
             ('joinery',[1.35,.62,-1],[.58,29,0],3.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y>=24.59)&(y<=30)&np.isin(roles,["board","west","east","eye","peg","strap","bronze","tongue","carrier","pier","lintel"])
        if i==3:
            keep = np.isin(roles,['west','east','peg','eye'])&(abs(x)<1)&(abs(z)<1)
            for role,dx in [('west',-.56),('east',.56),('peg',1.95)]:
                tri[keep&(roles==role),:,0] += dx
            return keep
        return np.ones(len(tri),bool)
    compare('kalota',tri,rgb,views,filters)


if __name__=='__main__':
    main()
