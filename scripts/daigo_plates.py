"""python -m scripts.daigo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.daigo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(chain="edaa34",drive="ffb729",axle="398c89",journal="a32c1a",
                  sutra="ffe5a2",pillar="b73321",hashira="c43420",kurin="c39749",rail="cc3221")
    path = OUT/"daigo.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.56,.43,-1],[0,19,0],91,None),
             ("interior",[.6,.58,-1],[27,3,0],28,None),
             ("section",[0,0,-1],[0,27,0],62,(2,0)),
             ("joinery",[.8,.36,-1],[0,39.68,0],5.4,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>11)&(y<8.4)&(z>-3.4)&~np.isin(roles,["kawara","taruki","fascia"])
        if i==3:
            tri[roles=="drive",:,2] -= 1.1
            return np.isin(roles,["chain","drive","journal","axle","boss","bearing","shinbashira","saddle"])
        return np.ones(len(tri),bool)
    compare('daigo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
