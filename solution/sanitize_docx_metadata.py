"""Clear author metadata from a generated anonymous DOCX, without changing pages."""
from pathlib import Path
import argparse
import hashlib
import zipfile
import xml.etree.ElementTree as ET


def clean(path):
    path=Path(path).resolve()
    with zipfile.ZipFile(path) as z:
        entries=[(item,z.read(item.filename)) for item in z.infolist()]
        document_hash=hashlib.sha256(z.read('word/document.xml')).hexdigest()
    output=[]
    for item,content in entries:
        if item.filename=='docProps/core.xml':
            root=ET.fromstring(content)
            for child in root:
                if child.tag.split('}')[-1] in {'creator','lastModifiedBy'}:child.text=''
            content=ET.tostring(root,encoding='utf-8',xml_declaration=True)
        output.append((item,content))
    temporary=path.with_suffix('.metadata.tmp.docx')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
        for item,content in output:z.writestr(item,content)
    with zipfile.ZipFile(temporary) as z:
        if hashlib.sha256(z.read('word/document.xml')).hexdigest()!=document_hash:
            raise ValueError('Page content changed during metadata cleanup')
    temporary.replace(path)
    print(path.name+': anonymous metadata cleared; document XML unchanged')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');a=p.parse_args()
    for path in a.paths:clean(path)
