"""Verify attributed illustrations, snippets, generated chapters and final PDFs."""
from pathlib import Path
import ast
import hashlib
import json
import re
import subprocess
import pymupdf as fitz
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]


def main():
    sources=json.loads((ROOT/'research/seedream55/sources.json').read_text(encoding='utf-8'))['sources']
    source_ids={s['id'] for s in sources}
    report={'version':'0.3','date':'2026-12-01','chapters':{},'illustrations':{}}
    bodies=[]
    for p in sorted((ROOT/'series/seedream55').glob('s[0-9][0-9]-*.md')):
        body=p.read_text(encoding='utf-8')
        ids=json.loads(re.search(r'^source_ids:\s*(\[.*\])',body,re.M)[1])
        assert set(ids)<=source_ids,p
        assert body.count('## 本章要点')==1,p
        assert not re.search(r'codec|product-A|author_render|make_demo_data|verify_demo|data-examples|seedream-teaching|unicode_ids',body,re.I),p
        assert body.count('$$')%2==0,p
        code_blocks=re.findall(r'~~~python\s*\n(.*?)~~~',body,re.S)
        for code in code_blocks:
            ast.parse(code)
        for value in re.findall(r'~~~json\s*\n(.*?)~~~',body,re.S):
            json.loads(value)
        report['chapters'][p.stem]={'chars':len(body),'python_snippets':len(code_blocks)}
        bodies.append(body)
    markdown='\n'.join(bodies)
    manifest=json.loads((ROOT/'research/seedream55/real-examples.json').read_text(encoding='utf-8'))
    assert len(manifest['examples'])==6
    assert manifest['dataset_archives_downloaded']==0
    assert manifest['generated_example_images']==0
    for entry in manifest['examples']:
        assert entry['source_id'] in source_ids
        assert f'{entry["id"]}.png' in markdown,entry['id']
        for key in ['png','pdf']:
            path=ROOT/entry[key]
            assert hashlib.sha256(path.read_bytes()).hexdigest()==entry[key+'_sha256'],path
        im=Image.open(ROOT/entry['png'])
        assert im.width>900 and im.height>300
        pdf=fitz.open(ROOT/entry['pdf'])
        assert len(pdf)==1
        assert pdf[0].get_pixmap().samples
        report['illustrations'][entry['id']]={'type':entry['type'],'page':entry['page'],
                                             'figure':entry['figure'],'png_shape':list(im.size)}
    report['arrays']=json.loads(subprocess.check_output(['python','examples/seedream55/verify_arrays.py'],cwd=ROOT,encoding='utf-8'))
    paths=list((ROOT/'chapters/seedream').glob('*.tex'))
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    subprocess.run(['python','scripts/build_seedream.py'],cwd=ROOT,check=True,capture_output=True)
    after={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert before==after
    tex='\n'.join(p.read_text(encoding='utf-8') for p in paths)
    labels=re.findall(r'\\label\{([^}]+)\}',tex)
    refs=re.findall(r'\\hyperref\[([^]]+)\]',tex)
    assert len(labels)==len(set(labels))
    assert not set(refs)-set(labels)
    for entry in manifest['examples']:
        assert entry['pdf'] in tex
    report['tex']={'reproducible':True,'unique_labels':len(labels),'source_refs':len(refs)}
    # Verify every quoted statement against the fixed source AST, allowing reflow.
    nodes=[]
    for filename in ['pipeline_qwenimage_edit.py','transformer_qwenimage.py']:
        tree=ast.parse((ROOT/'build/seedream-research'/filename).read_text(encoding='utf-8'))
        nodes.extend(ast.dump(n,include_attributes=False) for n in ast.walk(tree) if isinstance(n,ast.Assign))
    for filename,marker in [('s02-vae.md','image_latents = retrieve_latents('),
                            ('s04-mmdit.md','joint_query = torch.cat('),
                            ('s16-engineering.md','latents = latents.view('),
                            ('s16-engineering.md','latent_model_input = torch.cat(')]:
        body=(ROOT/'series/seedream55'/filename).read_text(encoding='utf-8')
        code=next(c for c in re.findall(r'~~~python\s*\n(.*?)~~~',body,re.S) if c.startswith(marker))
        assert all(ast.dump(n,include_attributes=False) in nodes for n in ast.parse(code).body),filename
    report['source_excerpts_match_pinned_code']=True
    report['pdfs']={}
    for name in ['Seedream55','StabelDiffusion']:
        path=ROOT/f'{name}.pdf'
        doc=fitz.open(path)
        log=(ROOT/'build'/name/f'{name}.log').read_text(encoding='utf-8',errors='replace')
        issues=re.findall(r'^(?:Overfull.*|Missing character:.*|.*LaTeX Error.*|.*Undefined control sequence.*|.*LaTeX Warning:.*undefined.*|.*multiply defined.*)$',log,re.M)
        assert not issues,(name,issues)
        start=next(r[2]-1 for r in doc.get_toc() if '公开能力、历史演进与证据边界' in r[1])
        text='\n'.join(doc[i].get_text() for i in range(start,len(doc)))
        assert not re.search(r'codec|product-A|author_render|make_demo_data|seedream-teaching',text,re.I)
        report['pdfs'][name]={'pages':len(doc),'bytes':path.stat().st_size,
                             'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'issues':issues}
    report['content_counts']=json.loads((ROOT/'research/seedream55/build-content.json').read_text(encoding='utf-8'))
    output=ROOT/'research/seedream55/implementation-20261201.json'
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='chapters'},ensure_ascii=False))


if __name__=='__main__':
    main()
