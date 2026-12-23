"""Generate only. Never execute model output here."""
import json
from pathlib import Path
from glm_edge import GlmEdge, Tokenizer, chat_ids

root = Path(__file__).resolve().parent
out = root / 'test_data/coding'
tasks = {
 '2_search':'Implement binary_search(a, x) on sorted integers. Return an index or -1 if absent. Use binary search.',
 '2_flatten':'Implement flatten(xs) recursively flattening arbitrarily nested Python lists of integers into one list.',
 '3_coins':'Implement min_coins(coins, amount) for unlimited positive coins. Return minimum count or -1 if impossible. Use dynamic programming.',
 '3_lcs':'Implement lcs(a,b) returning the length of the longest common subsequence of two strings using dynamic programming.',
 '4_class':'Implement class Stack with push(x), pop(), and peek(). Empty pop and peek must raise IndexError. Instances must be independent.',
 '4_file':'Implement read_numbers(path) reading one integer per line from a UTF-8 file. Skip blank and invalid lines, return list of ints, return [] if file missing.',
 '5_average':'Fix average(xs) to correctly average all numbers including negatives and return None for empty input. Existing code:\ndef average(xs):\n    return sum(xs) // len(xs)',
 '5_mutable':'Fix shared default list but preserve mutation of an explicitly supplied list. Existing code:\ndef append_item(x, items=[]):\n    items.append(x)\n    return items',
 '6_modules':'Implement two Python files. price.py defines total(prices) summing the list. invoice.py imports total from price and defines invoice(prices) returning the string USD followed by a space and the total with two decimal places. Return two separate Python fenced code blocks in that order.'
}
net = GlmEdge.load(root/'model').to('mps')
tok = Tokenizer.from_file(str(root/'model/tokenizer.json'))

def ask(name, prompt):
    tokens = net.generate(chat_ids(tok,prompt), 320)
    text = tok.decode(tokens)
    (out / (name+'.json')).write_text(json.dumps(dict(prompt=prompt, response=text, tokens=len(tokens)),indent=2))
    print(name,len(tokens),text,flush=True)
    return text

for name, task in tasks.items():
    ask(name,task+' Return only Python code in Markdown code fences. No explanation.')

goal = 'Fix the bug in calc.py. The function must return the square of its input.'
source = 'def square(n):\n    return n + n'
request = ask('7_request',goal+' First inspect the file. Available tool: READ calc.py. Respond with exactly READ calc.py and nothing else.')
if request.strip() == 'READ calc.py':
    ask('7_patch',goal+'\nYour action: READ calc.py\nTool result:\n'+source+'\nReturn the complete corrected file in one Python code fence.')
