"""Extract a few attributed paper illustrations; never fetch complete datasets."""
from pathlib import Path
import hashlib
import json
import pymupdf as fitz

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parents[1]
OUT=ROOT/'assets/seedream/examples'


def find_paper(code):
    matches=[p for p in (WORKSPACE/'AI图像进展').rglob('*.pdf') if code in p.name]
    if len(matches)!=1:
        raise ValueError((code,matches))
    return matches[0]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    reading=WORKSPACE/'downloads/Seedream5.5_Seedance2.5_ReadingPack'
    definitions=[
        {'id':'seed-edit-pairs','paper':find_paper('2405.04007'),'page':1,
         'clip':[107,217,503,454],'figure':'Figure 1',
         'url':'https://arxiv.org/abs/2405.04007v1','source_id':'seed-data-edit',
         'type':'published_dataset_examples',
         'description':'Three sources of editing data: automatic pairs, real requests, expert multi-turn edits.'},
        {'id':'qwen-text-training','paper':reading/'I04_Qwen_Image_2508.02324v1.pdf','page':14,
         'clip':[70,69,526,326],'figure':'Figure 13',
         'url':'https://arxiv.org/abs/2508.02324v1','source_id':'qwen-image',
         'type':'published_training_data_synthesis_examples',
         'description':'Pure rendering, text in a natural scene, and structured text layout.'},
        {'id':'qwen-text-reconstruction','paper':reading/'I04_Qwen_Image_2508.02324v1.pdf','page':26,
         'clip':[70,68,526,239],'figure':'Figure 17',
         'url':'https://arxiv.org/abs/2508.02324v1','source_id':'qwen-image',
         'type':'published_reconstruction_comparison',
         'description':'Original and reconstructed small text, not a released training dataset row.'},
        {'id':'imgedit-history','paper':find_paper('2505.20275'),'page':20,
         'clip':[109,69,503,374],'figure':'Figure 9',
         'url':'https://arxiv.org/abs/2505.20275v1','source_id':'imgedit-data',
         'type':'published_multiturn_dataset_examples',
         'description':'Content memory, pronoun resolution, and version backtracking.'},
        {'id':'pico-preference','paper':find_paper('2510.19808'),'page':6,
         'clip':[74,245,540,407],'figure':'Figure 4',
         'url':'https://arxiv.org/abs/2510.19808v1','source_id':'pico-banana-data',
         'type':'published_preference_dataset_example',
         'description':'Same input and instruction paired with successful and failed straw relocation.'},
        {'id':'layered-text-example','paper':reading/'I05_Qwen_Image_Layered_2512.15603v1.pdf','page':3,
         'clip':[58,255,553,379],'figure':'Figure 3, middle rows',
         'url':'https://arxiv.org/abs/2512.15603v1','source_id':'qwen-layered',
         'type':'published_model_decomposition_result',
         'description':'Input posters and decomposed background, decorative, and text layers; not claimed as training ground truth.'},
    ]
    manifest=[]
    for item in definitions:
        source=fitz.open(item['paper'])
        page=source[item['page']-1]
        box=fitz.Rect(item['clip'])
        # The crop is embedded as a PDF page; the book retains source vector text.
        pdf=fitz.open()
        target=pdf.new_page(width=box.width,height=box.height)
        target.show_pdf_page(target.rect,source,item['page']-1,clip=box)
        pdf_path=OUT/f'{item["id"]}.pdf'
        if pdf_path.exists():
            pdf_path.unlink()
        pdf.save(pdf_path,garbage=4,deflate=True)
        pdf.close()
        png_path=OUT/f'{item["id"]}.png'
        page.get_pixmap(matrix=fitz.Matrix(3,3),clip=box,alpha=False).save(png_path)
        mode='vector_clip'
        if pdf_path.stat().st_size>3_000_000:
            # Some source figures are one huge page raster; retain only the crop.
            pdf_path.unlink()
            raster=fitz.open()
            target=raster.new_page(width=box.width,height=box.height)
            target.insert_image(target.rect,filename=str(png_path))
            raster.save(pdf_path,garbage=4,deflate=True)
            raster.close()
            mode='raster_crop_216dpi'
        manifest.append({**{k:v for k,v in item.items() if k!='paper'},
                         'render_mode':mode,
                         'local_source':item['paper'].relative_to(WORKSPACE).as_posix(),
                         'source_sha256':hashlib.sha256(item['paper'].read_bytes()).hexdigest(),
                         'png':png_path.relative_to(ROOT).as_posix(),
                         'png_sha256':hashlib.sha256(png_path.read_bytes()).hexdigest(),
                         'pdf':pdf_path.relative_to(ROOT).as_posix(),
                         'pdf_sha256':hashlib.sha256(pdf_path.read_bytes()).hexdigest()})
    report={'date':'2026-12-01','collection':'Crops of existing local public papers',
            'dataset_archives_downloaded':0,'generated_example_images':0,
            'examples':manifest}
    (ROOT/'research/seedream55/real-examples.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'figures':len(manifest),'dataset_archives_downloaded':0},ensure_ascii=False))


if __name__=='__main__':
    main()
