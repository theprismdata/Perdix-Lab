"""Bounded file tool experiment. No generated code is executed."""
from pathlib import Path
import tempfile
import json
from glm_edge import GlmEdge, Tokenizer, chat_ids

root = Path(__file__).resolve().parent
net = GlmEdge.load(root/'model').to('mps')
tok = Tokenizer.from_file(str(root/'model/tokenizer.json'))
goal = """Fix square(n) in calc.py to return the square of n. Inspect before writing.
Choose one action per turn. Output only one of these commands:
READ calc.py
WRITE calc.py followed by a newline and the full plain Python source
DONE"""
history = []
with tempfile.TemporaryDirectory() as temp:
    path = Path(temp)/'calc.py'
    path.write_text('def square(n):\n    return n + n\n')
    read = False
    for _ in range(4):
        prompt = goal + ''.join('\nAction: '+a+'\nResult: '+b for a,b in history)
        action = tok.decode(net.generate(chat_ids(tok,prompt),120)).strip()
        if action == 'READ calc.py':
            result = path.read_text()
            read = True
        elif read and action.startswith('WRITE calc.py\n'):
            path.write_text(action.split('\n',1)[1])
            result = 'Saved'
        elif action == 'DONE':
            history.append((action,'Stopped'))
            break
        else:
            result = 'Invalid command or missing read'
        history.append((action,result))
    record = dict(goal=goal,history=history,source=path.read_text())
    print(record)
    (root/'test_data/coding/agent.json').write_text(json.dumps(record,indent=2))
