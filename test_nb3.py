"""Test imports step by step."""
import asyncio, sys, uuid

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import nbformat, nbclient

def run_cell(code, timeout=60):
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(code)]
    for cell in nb.cells:
        cell['id'] = uuid.uuid4().hex[:8]
    client = nbclient.NotebookClient(nb, timeout=timeout, kernel_name='python3')
    try:
        client.execute()
        outs = nb.cells[0].get('outputs', [])
        texts = [o.get('text','') or o.get('traceback','') for o in outs]
        return True, ' '.join(str(t) for t in texts)
    except Exception as e:
        return False, str(e)

tests = [
    ("numpy pandas", "import numpy as np, pandas as pd; print('np', np.__version__, 'pd', pd.__version__)"),
    ("matplotlib Agg", "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; print('mpl', matplotlib.__version__)"),
    ("seaborn", "import seaborn as sns; print('sns', sns.__version__)"),
    ("sklearn", "from sklearn.ensemble import RandomForestClassifier; print('sklearn ok')"),
    ("full imports", """
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
print('all imports ok')
"""),
]

for name, code in tests:
    ok, out = run_cell(code, timeout=120)
    status = 'OK' if ok else 'FAIL'
    print(f'[{status}] {name}: {out[:100]}')
