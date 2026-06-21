"""
Executa um notebook Jupyter sem kernel:
- exec() + compile 'single' para capturar último valor de expressão
- Captura stdout/stderr via io.StringIO
- Captura figuras matplotlib como PNG base64
- Captura DataFrames pandas como HTML + texto
- Salva outputs no próprio .ipynb
"""
import sys
import io
import uuid
import base64
import traceback
import contextlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat


NOTEBOOK = 'qnbench_ml_detection_1.ipynb'

# plt.show() com backend Agg é no-op, mas por segurança interceptamos
# para capturar figuras antes de qualquer fechamento implícito.
_CAPTURED_FIGS: list = []
_ORIG_SHOW = plt.show

def _patched_show(*args, **kwargs):
    for i in plt.get_fignums():
        fig = plt.figure(i)
        if fig not in _CAPTURED_FIGS:
            _CAPTURED_FIGS.append(fig)

plt.show = _patched_show


def _fig_to_output(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode()
    return nbformat.v4.new_output(
        'display_data',
        data={'image/png': img_b64, 'text/plain': ['<Figure>']},
        metadata={'image/png': {'width': 900}}
    )


def _capture_figures():
    outputs = []
    seen = set()
    # Figuras marcadas por plt.show()
    for fig in _CAPTURED_FIGS:
        if id(fig) not in seen:
            outputs.append(_fig_to_output(fig))
            seen.add(id(fig))
    _CAPTURED_FIGS.clear()
    # Figuras abertas mas não via plt.show()
    for i in plt.get_fignums():
        fig = plt.figure(i)
        if id(fig) not in seen:
            outputs.append(_fig_to_output(fig))
            seen.add(id(fig))
    plt.close('all')
    return outputs


def _obj_to_output(obj):
    """Tenta representar obj como output de célula."""
    if obj is None:
        return None
    try:
        import pandas as pd
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            return nbformat.v4.new_output(
                'execute_result',
                data={'text/html': obj.to_html(max_rows=20),
                      'text/plain': [repr(obj)]},
                metadata={}, execution_count=0
            )
    except ImportError:
        pass
    text = repr(obj)
    return nbformat.v4.new_output(
        'execute_result',
        data={'text/plain': [text]},
        metadata={}, execution_count=0
    )


def _split_last_expr(src):
    """
    Separa a última linha como expressão somente se estiver em nível 0
    (sem indentação). Linhas indentadas fazem parte de blocos (for/if/etc.)
    e não podem ser separadas.
    """
    lines = src.rstrip().splitlines()
    if not lines:
        return src, None
    raw_last = lines[-1]
    # Ignora se a linha está indentada (parte de um bloco)
    if raw_last != raw_last.lstrip():
        return src, None
    last = raw_last.strip()
    if not last or last.startswith('#'):
        return src, None
    try:
        compile(last, '<expr>', 'eval')
        body = '\n'.join(lines[:-1])
        return body, last
    except SyntaxError:
        return src, None


def execute_notebook(path):
    with open(path, encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)

    # Garantir IDs de células
    for cell in nb.cells:
        if not cell.get('id'):
            cell['id'] = uuid.uuid4().hex[:8]

    namespace = {'__name__': '__main__'}
    exec_count = 0

    for cell in nb.cells:
        if cell['cell_type'] != 'code':
            continue
        src = cell['source'].strip()
        if not src:
            continue

        exec_count += 1
        cell['execution_count'] = exec_count
        cell['outputs'] = []
        plt.close('all')

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        result_obj = None

        body_src, expr_src = _split_last_expr(src)

        try:
            with contextlib.redirect_stdout(stdout_buf), \
                 contextlib.redirect_stderr(stderr_buf):
                if body_src.strip():
                    exec(compile(body_src, f'<cell_{exec_count}_body>', 'exec'),
                         namespace)
                if expr_src:
                    result_obj = eval(
                        compile(expr_src, f'<cell_{exec_count}_expr>', 'eval'),
                        namespace
                    )
        except Exception:
            tb = traceback.format_exc()
            ename = type(sys.exc_info()[1]).__name__
            evalue = str(sys.exc_info()[1])
            cell['outputs'].append(nbformat.v4.new_output(
                'error', ename=ename, evalue=evalue,
                traceback=tb.splitlines()
            ))
            print(f'  [ERRO] Célula {exec_count}: {ename}: {evalue}')
        else:
            if result_obj is not None:
                out = _obj_to_output(result_obj)
                if out:
                    out['execution_count'] = exec_count
                    cell['outputs'].append(out)

        # stdout / stderr
        out_text = stdout_buf.getvalue()
        err_text = stderr_buf.getvalue()
        if out_text:
            cell['outputs'].append(
                nbformat.v4.new_output('stream', name='stdout', text=out_text))
        if err_text:
            cell['outputs'].append(
                nbformat.v4.new_output('stream', name='stderr', text=err_text))

        # Figuras
        cell['outputs'].extend(_capture_figures())

        n_out = len(cell['outputs'])
        preview = out_text[:100].replace('\n', ' ') if out_text else '(sem texto)'
        print(f'  Célula {exec_count:02d}: {n_out} output(s) — {preview}')

    with open(path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)

    print(f'\n[OK] {path} salvo com outputs ({exec_count} células executadas).')


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else NOTEBOOK
    print(f'Executando: {path}\n')
    execute_notebook(path)
