"""Create the five-page portfolio from saved outputs and reviewable course text."""
from pathlib import Path
import json
import textwrap
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.lib.pagesizes import A4
from PIL import Image
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix

out = Path('outputs')
roc = np.load(out/'roc.npz')
latency = np.load(out/'latency.npy').mean(axis=0)
case = (out/'reports/P0174.json').read_text(encoding='utf8')
sample = json.loads(case)
width, height = A4
pdf = Canvas('PORTFOLIO.pdf', pagesize=A4)
pdf.setTitle('mRNA-VIP | Applied AI engineering portfolio')
ink, teal, muted, pale = '#172E46', '#006D69', '#466177', '#E8F4F1'


def line(x, y, text, size=11, font='Helvetica', color=ink):
    assert x + pdf.stringWidth(text, font, size) < width-25, text
    pdf.setFillColor(HexColor(color))
    pdf.setFont(font, size)
    pdf.drawString(x, y, text)


def panel(x,y,w,h):
    pdf.setFillColor(HexColor(pale))
    pdf.roundRect(x,y,w,h,8,fill=1,stroke=0)


def paragraph(y, text, size=11, x=44, span=506, leading=16):
    for row in simpleSplit(text, 'Helvetica', size, span):
        line(x,y,row,size)
        y -= leading
    return y


def heading(y, text):
    line(44,y,text,15,'Helvetica-Bold',teal)


def page(number, section, title):
    if number > 1:
        pdf.showPage()
    line(44,791,'mRNA-VIP     /     APPLIED AI CASE STUDY',10,'Helvetica-Bold',teal)
    line(402,791,section,10,'Helvetica-Bold',muted)
    line(44,736,title,27,'Helvetica-Bold')
    pdf.setStrokeColor(HexColor('#B9D8D4'))
    pdf.line(44,62,551,62)
    line(44,41,'Student engineering project - not clinical guidance.',10,'Helvetica-Bold',teal)
    line(518,41,f'{number} / 5',10,'Helvetica-Bold')


def figure(name, x, y, w, h):
    path = out/'figures'/name
    with Image.open(path) as im:
        scale = min(w/im.width,h/im.height)
        dw, dh = im.width*scale, im.height*scale
    pdf.drawImage(str(path), x+(w-dw)/2, y+(h-dh)/2, dw, dh)


page(1,'01    /    CLASSIFICATION','Predicting a reaction label')
paragraph(700,'The project compares classifiers on 500 synthetic records, examines attention on a short sequence and retrieves passages from a course guide. A local language model produces a structured exercise report. The score estimates a dataset label, not medical suitability.')
panel(44,562,507,69)
for x,n,label in [(60,'400 / 100','TRAIN / TEST'),(228,'72%','TEST ACCURACY'),(399,'0.702','POSITIVE F1')]:
    line(x,593,n,21,'Helvetica-Bold',teal)
    line(x,576,label,9,'Helvetica-Bold',muted)
heading(531,'How the modules connect')
for i,s in enumerate(['Records  >  preprocessing  >  classifier  >  risk score + ROC',
                      'Course guide  >  MiniLM vectors  >  Chroma  >  excerpts',
                      'Risk output + excerpts  >  Qwen  >  JSON checks  >  reports',
                      'Sequence  >  attention map  +  ROC + timing logs  >  dashboard']):
    line(47,507-19*i,s,11,'Courier')
heading(414,'Same split, two baselines')
line(46,388,'Model                 Precision   Recall      F1    TN / FP / FN / TP',10,'Courier-Bold')
line(46,367,'Logistic regression       .733     .673    .702    39 / 12 / 16 / 33',10,'Courier')
line(46,348,'Random forest             .640     .653    .646    33 / 18 / 17 / 32',10,'Courier')
paragraph(319,'Logistic regression caught one additional positive and made six fewer false alarms. With only 400 training rows, the simpler model may generalize better. The 16 missed positives make it unsuitable for individual decisions.')
heading(242,'What tuning changed')
paragraph(218,'Five repeats of five stratified folds tested 66 configurations at nine thresholds. Each fold fitted its own imputation and scaling. The validation peak of 74.10% fell to 71% on the benchmark. Requiring F1 and probability error no worse than baseline selected ordered logistic regression (C = 0.2), which tied the original at 72%. The original remains active.')
paragraph(121,'Source: supplied course CSV. Full metrics, confusion matrices and all 594 development results are in outputs/figures and outputs/validation.csv.',10)

page(2,'02    /    ATTENTION','What each position attends to')
figure('attention_heatmap.png',65,390,465,329)
body = Path('PORTFOLIO.md').read_text(encoding='utf-8-sig')
explanation = body.split('![Attention]')[1].split('\n\n',1)[1].split('## 3')[0]
y = 361
for part in explanation.strip().split('\n\n'):
    y = paragraph(y,part)-10
assert y > 67
line(44,81,'Check: the independent PyTorch calculation agrees with the NumPy output.',10,'Helvetica-Bold',teal)

page(3,'03    /    RETRIEVAL','Finding evidence in the guide')
paragraph(698,'LangChain splits the guide into four windows of about 350 tokens, with about 50 tokens shared between neighbors. This keeps short paragraphs together across most boundaries. The encoder pools spans of at most 200 tokens so the end of a window is not silently lost.')
paragraph(620,'MiniLM embeddings and original text persist locally in Chroma. The report process opens that index again and ranks chunks by cosine distance. Three of four passages are returned for an accepted default query.')
heading(550,'Five retrieval checks')
checks = [('Refrigeration','How long can thawed vials stay refrigerated?', 'generally considered stable for up to 30 days'),
          ('Transport','What transport excursions require quarantine?', 'Deviations lasting longer than 1 hour require the batch to be quarantined'),
          ('Age bands','Which age groups require pediatric doses?', 'Ages 5 to 11 years: intermediate pediatric dose tier'),
          ('Contraindications','What allergic reactions are contraindications?', 'Known severe allergic reaction (e.g., anaphylaxis)'),
          ('Reporting','When must severe adverse events be reported?', 'must be documented within 24 hours of occurrence')]
rows = (out/'retrieval.md').read_text(encoding='utf8').splitlines()[2:]
for i,(_,question,excerpt) in enumerate(checks):
    assert question in rows[i] and excerpt in rows[i]
    y = 513-65*i
    panel(44,y-29,507,54)
    line(57,y+5,question,11,'Helvetica-Bold')
    line(57,y-14,'"'+excerpt+'..."',10,'Helvetica',teal)
heading(190,'A failure that changed the design')
paragraph(165,'The original search returned storage text for a football question because even unrelated queries have a nearest neighbor. Now a best cosine distance above 0.74 triggers abstention. This threshold passed the six course checks; it is not validated for arbitrary subjects.')
line(44,87,'Source: supplied teaching guide, sections 1-4. Complete passages: outputs/retrieval.md.',10,'Helvetica',muted)

page(4,'04    /    GENERATION','From evidence to checked JSON')
paragraph(696,'Case P0174 comes from the original benchmark. The saved classifier supplies the probability and case features. The retrieved guide supplies the reference text. Neither the patient ID nor the observed reaction label is passed to the language model.')
panel(44,331,507,292)
y=598
for row in case.strip().splitlines():
    for segment in textwrap.wrap(row, width=83, replace_whitespace=False, subsequent_indent='      '):
        line(56,y,segment,9.5,'Courier')
        y -= 14
assert y > 325
heading(302,'What is generated and what is enforced')
paragraph(277,'Qwen generates the complete JSON token sequence through LangChain. A grammar constrains the simulated result, amount and disclaimer, and offers grounded wording and quotation choices. The model does not independently prescribe or make a clinical decision.')
paragraph(200,'Pydantic checks the raw output. Unsupported statements trigger one retry. A separate guard withholds amounts above the allowed candidate. The course field labeled FDA is a quotation from the teaching guide, not an FDA citation.')
paragraph(124,'A pass means only that the existing synthetic candidate passed the exercise checks. Zero means withheld. The guide does not establish a universal maximum or real eligibility.',10)

page(5,'05    /    EVALUATION','Results and reproduction')
figure('dashboard.png',30,528,535,180)
auc = roc_auc_score(roc['y'],roc['scores'])
paragraph(500,f'The ROC area is {auc:.3f}. Across five cases, retrieval averaged {latency[0]:.3f} seconds and report generation averaged {latency[1]:.2f} seconds. Model loading is excluded. The heatmap is a separate math demonstration, not a classifier feature.')
heading(422,'Limits and next checks')
for i,s in enumerate([
    'The benchmark influenced selection. Use an independent cohort or nested validation before claiming any improvement.',
    'The retrieval checks cover only a small guide. Evaluate paraphrases and unrelated questions on a separate labeled query set.',
    'The reference is a teaching exercise. Check citation relevance with independent reviewers and test more missing-input and unit-conversion cases.']):
    line(45,393-52*i,f'0{i+1}',11,'Helvetica-Bold',teal)
    paragraph(393-52*i,s,11,76,470)
heading(233,'Reproduce locally  /  PowerShell')
panel(44,139,507,76)
for i,s in enumerate(['py -3.12 -m venv .venv','.venv/Scripts/python -m pip install -r requirements.txt',
                      '.venv/Scripts/python run.py']):
    line(56,194-i*20,s,10,'Courier')
paragraph(111,'Run from the project root. The first run downloads MiniLM and Qwen. No paid API is needed. See README.md for offline execution and individual stages.',10)
pdf.save()
