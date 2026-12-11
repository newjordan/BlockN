"""Check the exported default palace's roof plan against Bavaria LoD2 in ridge metres.
Usage: python check_roofs.py 630_5268.gml palace.architecture.json output.png
Yellow = LoD2 roof boundaries, blue = actual placed slate (1:1 plan scale).
"""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw


def check(tile, document, image):
    ns = {'g':'http://www.opengis.net/gml','b':'http://www.opengis.net/citygml/building/1.0'}
    castle = next(b for b in ET.parse(tile).findall('.//b:Building',ns)
                  if b.findtext('g:name','',ns)=='Schloss Neuschwanstein')
    drawing=Image.new('RGB',(1000,450),'#15232c'); pen=ImageDraw.Draw(drawing)
    def screen(points):return [(round(490+6*x),round(225-6*n)) for x,n in points]
    doc=json.loads(document.read_text());roof_members=0
    for p in doc['placements']:
        if p['role'] not in ('roof','spire'):continue
        v=np.asarray(p['parameters']['vertices'])*p['dimensions']+p['position']; roof_members+=1
        # Draw triangles, not vertex storage order.
        for face in p['parameters']['faces']:
            pen.polygon(screen(v[face][:,[0,2]]*[1,-1]), fill='#5091b3')
    angle=np.radians(25.291); rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    roofs=[]
    for pos in castle.findall('.//b:RoofSurface//g:exterior//g:posList',ns):
        v=np.fromstring(pos.text,sep=' ').reshape(-1,3); xy=(v[:,:2]-[631615.1191689349,5268603.162263218])@rot+[-6.36,3.03]; heights=v[:,2]-961.75
        roofs.append(np.column_stack((xy,heights)));pen.line(screen(xy),fill='#ffbc53',width=1)
    drawing.save(image);v=np.vstack(roofs);print(castle.attrib, 'roofType',castle.findtext('b:roofType','',ns),'roof surfaces',len(roofs),'placed roof members',roof_members)
    for label,data in [('min',v.min(0)),('max',v.max(0)),('highest',v[v[:,2].argmax()])]:print(label,np.round(data,2))
    for k,poly in enumerate(roofs):
        if np.ptp(poly[:,0])>18 and poly[:,2].max()>35:print(k,'Palas roof x,n,height range',np.round(poly.min(0),1),np.round(poly.max(0),1))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tile',type=Path);p.add_argument('document',type=Path);p.add_argument('image',type=Path);a=p.parse_args();check(a.tile,a.document,a.image)
