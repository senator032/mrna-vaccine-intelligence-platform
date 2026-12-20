"""Render the portfolio for visual inspection and verify page geometry."""
from pathlib import Path
import pymupdf
from PIL import Image

target = Path('.preview')
target.mkdir(exist_ok=True)
with pymupdf.open('PORTFOLIO.pdf') as doc:
    assert len(doc) == 5
    sheet = Image.new('RGB',(3*390,2*550),'#cccccc')
    for n,page in enumerate(doc):
        assert 'not clinical guidance' in page.get_text()
        for block in page.get_text('blocks'):
            assert page.rect.contains(pymupdf.Rect(block[:4]))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5))
        pix.save(str(target/f'page{n+1}.png'))
        img = Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
        img.thumbnail((386,546))
        sheet.paste(img,(390*(n%3),550*(n//3)))
    sheet.save(target/'all.png')
print('Verified five portfolio pages.')
