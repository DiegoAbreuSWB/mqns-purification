"""Runner alternativo: aplica event loop policy e executa o notebook."""
import sys
import asyncio

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import nbformat
from nbclient import NotebookClient

NOTEBOOK = 'qnbench_ml_detection_1.ipynb'

with open(NOTEBOOK, encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

# Adicionar IDs às células manualmente (compatibilidade nbformat 5.x)
import uuid
for cell in nb.cells:
    if 'id' not in cell or not cell['id']:
        cell['id'] = uuid.uuid4().hex[:8]

client = NotebookClient(
    nb,
    timeout=600,
    kernel_name='python3',
    resources={'metadata': {'path': '.'}},
)

async def run():
    async with client.async_setup_kernel():
        await client.async_execute()

asyncio.run(run())

with open(NOTEBOOK, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print(f'[OK] {NOTEBOOK} executado e salvo.')
