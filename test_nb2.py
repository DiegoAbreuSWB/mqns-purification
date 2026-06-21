"""Test: kernel execution of just 'print(1+1)'."""
import asyncio, sys, uuid

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import nbformat, nbclient

nb = nbformat.v4.new_notebook()
nb.cells = [nbformat.v4.new_code_cell('print(1+1)')]
for cell in nb.cells:
    cell['id'] = uuid.uuid4().hex[:8]

client = nbclient.NotebookClient(nb, timeout=30, kernel_name='python3')
try:
    client.execute()
    print('Success!')
    for cell in nb.cells:
        print('outputs:', cell.get('outputs'))
except Exception as e:
    print(f'FAILED: {e}')
