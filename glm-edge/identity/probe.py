from glm_edge import *
root=Path(__file__).resolve().parent
base=root.parent/'model-tunning-1'
t=Tokenizer.from_file(str(base/'tokenizer.json'))
m=GlmEdge.load(base).to('mps')
q='너의 이름이 뭐야'
def encode(text):return t.encode(text,add_special_tokens=False).ids
def ask(q,n=75):
 a=m.generate(chat_ids(t,q),n)
 print(q,repr(t.decode(a)),flush=True)
 return a
if __name__=='__main__':
 with torch.inference_mode():
  for i,s in enumerate([q,'너의 이름이 뭐야?','너는 누구야?','What is your name?']):
   a=ask(s)
   (root/f'base{i}.json').write_text(json.dumps([s,a]))
