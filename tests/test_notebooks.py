"""Check the calls of moraine in the tutorial notebooks against the code; the notebooks are not run."""
import ast
import importlib
import inspect
import json

import pytest

from conftest import REPO

NOTEBOOKS = sorted(p for p in (REPO / 'nbs' / 'Tutorials').rglob('*.ipynb') if '.ipynb_checkpoints' not in p.parts)


def _imported(tree, names, problems):
    """add the names that the import statements of a cell bind to moraine and its members to `names`"""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split('.')[0] == 'moraine':
                    try:
                        module = importlib.import_module(a.name)
                    except ImportError as e:
                        problems.append(f'import {a.name}: {e}')
                        continue
                    names[a.asname or 'moraine'] = module if a.asname else importlib.import_module('moraine')
        elif isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] == 'moraine':
            for a in node.names:
                try:
                    module = importlib.import_module(node.module)
                    names[a.asname or a.name] = (getattr(module, a.name) if hasattr(module, a.name)
                                                 else importlib.import_module(f'{node.module}.{a.name}'))
                except ImportError as e:
                    problems.append(f'from {node.module} import {a.name}: {e}')


def _called(func, names):
    """dotted name and object of the function of a call when it is a member of moraine, else (None, None)"""
    attrs = []
    while isinstance(func, ast.Attribute):
        attrs.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name) or func.id not in names:
        return None, None
    obj, name = names[func.id], func.id
    for attr in reversed(attrs):
        obj, name = getattr(obj, attr, None), f'{name}.{attr}'
    return name, obj


def call_problems(cells):
    """the imports and calls of moraine in the sources of code cells that do not fit the code, one text each"""
    names, problems = {}, []
    for i, source in enumerate(cells):
        # the lines for the shell and the magics of IPython are not python
        code = '\n'.join('pass' if line.startswith(('!', '%')) else line for line in source.split('\n'))
        found = []
        tree = ast.parse(code)
        _imported(tree, names, found)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name, function = _called(node.func, names)
            if name is None:
                continue
            if function is None:
                found.append(f'{name} does not exist')
                continue
            if any(isinstance(a, ast.Starred) for a in node.args):
                continue
            signature = inspect.signature(function)
            keywords = {k.arg: None for k in node.keywords if k.arg}
            # with **spacing the other arguments are not known: only those that are given can be wrong
            bind = signature.bind_partial if any(k.arg is None for k in node.keywords) else signature.bind
            try:
                bind(*[None] * len(node.args), **keywords)
            except TypeError as e:
                found.append(f'{name}: {e}')
        problems += [f'code cell {i}: {p}' for p in found]
    return problems


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda p: f'{p.parent.name}/{p.stem}')
def test_calls_fit_the_code(path):
    cells = [''.join(c['source']) for c in json.loads(path.read_text())['cells'] if c['cell_type'] == 'code']
    problems = call_problems(cells)
    assert not problems, f'{path.relative_to(REPO)}:\n' + '\n'.join(problems)


def test_wrong_calls_are_found():
    cells = ['import moraine.cli as mc\nimport moraine as mr\nfrom moraine.api.utils_ import is_cuda_available',
             '!mkdir out\nmc.pc_gix("hix", "gix", shape=(3, 4))\nspacing = {}\nmc.pc_disp("ts", **spacing)\nprint(1)']
    assert call_problems(cells) == []
    assert call_problems(['from moraine.gone import f'])
    for wrong in ('mc.no_such_function()', 'mc.pc_gix("hix", "gix", size=(3, 4))', 'mc.pc_gix("hix")',
                  'mc.pc_disp("ts", nothing=1, **spacing)', 'mr.TempNet.from_nothing(3)'):
        problems = call_problems([*cells, wrong])
        assert len(problems) == 1 and problems[0].startswith('code cell 2'), (wrong, problems)
