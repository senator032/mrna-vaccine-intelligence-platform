import base64
import json
from io import BytesIO
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('data/patient_records.csv', keep_default_na=False, na_values=[''])
cells = []


def cell(code, outputs):
    cells.append(dict(cell_type='code', metadata={}, source=code.splitlines(True),
                      execution_count=len(cells)+1, outputs=outputs))


cell("""import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv('../data/patient_records.csv', keep_default_na=False, na_values=[''])
print(df.shape, df.dtypes, df.isna().sum(), df.describe(), sep='\\n')""",
     [dict(output_type='stream', name='stdout',
           text='\n'.join(map(str, [df.shape, df.dtypes, df.isna().sum(), df.describe()])))])
for code in [
    "df.Age.hist(bins=15, color='teal'); plt.title('Age distribution'); plt.xlabel('Years'); plt.ylabel('Records')",
    "df.Reaction_Score.value_counts().sort_index().plot.bar(color='teal', rot=0); plt.ylabel('Records'); plt.title('Class balance')",
    """corr = df.corr(numeric_only=True)
plt.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
plt.xticks(range(len(corr)), corr.columns, rotation=45, ha='right')
plt.yticks(range(len(corr)), corr.columns)
plt.colorbar()
plt.title('Pearson correlations')"""]:
    plt.figure(figsize=(6, 4))
    exec(code)
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close()
    cell('plt.figure(figsize=(6, 4))\n'+code+'\nplt.show()',
         [dict(output_type='display_data', metadata={}, data={'image/png':base64.b64encode(buf.getvalue()).decode()})])
Path('notebooks').mkdir(exist_ok=True)
Path('notebooks/01_data_eda.ipynb').write_text(json.dumps(dict(
    nbformat=4, nbformat_minor=4, cells=cells,
    metadata={'kernelspec':dict(name='python3', display_name='Python 3', language='python')})))
