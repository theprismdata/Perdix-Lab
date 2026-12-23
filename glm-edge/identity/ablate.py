from probe import *
_,a=json.loads((root/'base0.json').read_text())
p=chat_ids(t,q)+a[:54]
v=[]
b=m.model.layers[-1].mlp.down_proj
with torch.inference_mode():
 h=b.register_forward_pre_hook(lambda _,args:v.append(args[0][0,-1].float()))
 def run():
  z=m(torch.tensor([p],device='mps'),last_only=True)[0,0].float()
  return [z[38498].item(),z[6093].item(),z.softmax(0)[38498].item(),z.argmax().item()]
 before=run()
 h.remove()
 direction=(m.lm_head.weight[38498].float()-m.lm_head.weight[6093].float())*m.model.norm.weight.float()
 scores=v[0]*(direction@b.weight.float())
 results={'baseline':before}
 for k in [1,4,16,64,256]:
  indices=scores.topk(k).indices
  def block(_,args):
   x=args[0].clone()
   x[0,-1,indices]=0
   return (x,)
  h=b.register_forward_pre_hook(block)
  results[k]=dict(indices=indices.tolist(),values=run())
  h.remove()
  print(before,k,indices[:4].tolist(),results[k]['values'])
 (root/'ablation.json').write_text(json.dumps(results))
