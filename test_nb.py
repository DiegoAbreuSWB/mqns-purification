import asyncio, sys, uuid

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import nbformat, nbclient

nb_simple = nbformat.v4.new_notebook()
nb_simple.cells = [
    nbformat.v4.new_code_cell(
        'import matplotlib\nmatplotlib.use("Agg")\n'
        'import matplotlib.pyplot as plt\n'
        'import sklearn\n'
        'print("sklearn", sklearn.__version__)'
    ),
]
for cell in nb_simple.cells:
    cell['id'] = uuid.uuid4().hex[:8]

client = nbclient.NotebookClient(nb_simple, timeout=60, kernel_name='python3')
client.execute()
print('Test OK')
for cell in nb_simple.cells:
    for out in cell.get('outputs', []):
        print('OUTPUT:', out)
