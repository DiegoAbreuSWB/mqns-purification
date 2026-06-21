"""Runner que corrige event loop policy do Windows antes de executar o notebook."""
import asyncio
import sys

# Necessário no Windows + Python 3.13 para evitar ProactorEventLoop com zmq
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import nbformat
from nbclient import NotebookClient

NOTEBOOK = 'qnbench_ml_detection_1.ipynb'

with open(NOTEBOOK, encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

client = NotebookClient(nb, timeout=600, kernel_name='python3')
client.execute()

with open(NOTEBOOK, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print(f'[OK] {NOTEBOOK} executado e salvo com outputs.')
