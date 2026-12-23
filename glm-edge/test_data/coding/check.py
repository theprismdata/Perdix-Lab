"""Replay manually reviewed answers only, in temporary directories."""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
approved = json.loads((root/'reviewed.json').read_text())
helpers = """
def stack_order():
    s=Stack()
    s.push(1)
    s.push(2)
    return s.peek()==2 and s.pop()==2 and s.pop()==1

def independent():
    a,b=Stack(),Stack()
    a.push(1)
    b.push(2)
    return a.peek()==1 and b.peek()==2

def empty(method):
    try:
        getattr(Stack(),method)()
    except IndexError:
        return True
    return False

def mutate(items):
    before=items[:]
    return append_item(5,items) is items and items==before+[5]
"""
results = {}
cases = json.loads((root/'cases.json').read_text())
cases['3_coins_extended'] = cases['3_coins']
for name, tests in cases.items():
    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder)
        for file, text in [('valid','1\n-2\n3'),('mixed','4\nwrong\n\n5\n'),('empty','')]:
            (base/(file+'.txt')).write_text(text)
        path = root/(name+'.json')
        if not path.exists():
            results[name] = ['No answer']*len(tests)
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != approved.get(name):
            raise ValueError(f'Review changed code before running: {name}')
        blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```',json.loads(raw)['response'],re.S)
        files = ['price','invoice'] if name=='6_modules' else ['calc' if name=='7_patch' else 'answer']
        if len(blocks)!=len(files):
            results[name] = ['Invalid code block count']*len(tests)
            continue
        for file,block in zip(files,blocks):
            (base/(file+'.py')).write_text(block)
        setup = 'import sys\nsys.path.insert(0,".")\n'+''.join('from '+file+' import *\n' for file in files)
        results[name]=[]
        for test in tests:
            try:
                proc = subprocess.run([sys.executable,'-I','-c',setup+helpers+'\nassert '+test],
                                      cwd=base,capture_output=True,text=True,timeout=3)
                results[name].append('OK' if proc.returncode==0 else proc.stderr.strip().splitlines()[-1])
            except subprocess.TimeoutExpired:
                results[name].append('Timeout')
for name, values in results.items():
    print(name,values.count('OK'),len(values),[v for v in values if v!='OK'])
(root/'results.json').write_text(json.dumps(results,indent=2))
