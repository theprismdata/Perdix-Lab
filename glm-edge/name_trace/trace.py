from glm_edge import *
import math
root=Path(__file__).resolve().parent
base=root.parent/'model-tunning-1'
m=GlmEdge.load(base)
t=Tokenizer.from_file(str(base/'tokenizer.json'))
q='너의 이름이 뭐야'
ids=chat_ids(t,q)
data=dict(question=q,ids=ids,tokens=[t.id_to_token(i) for i in ids],steps=[])
print(data,flush=True)
layers=[]
def hook(block,args,out):
    x,c,s=args
    a=block.self_attn
    h=block.input_layernorm(x)
    k=rotate(a.k_proj(h).unflatten(-1,(4,128)).transpose(1,2),c,s)
    query=rotate(a.q_proj(h).unflatten(-1,(16,128)).transpose(1,2),c,s)
    att=((query[:,:,-1:].float()@k.repeat_interleave(4,1).float().transpose(-2,-1))/math.sqrt(128)).softmax(-1)[0,:,0]
    layers.append(dict(att=att.tolist(),delta=(out[0,-1].float()-x[0,-1].float()).norm().item()))
def ffn(layer,module,args,out):
    x=args[0][0,-1].float()
    z=x*module.weight[0].float()
    edges=[dict(i=i,x=x[i].item(),w=module.weight[0,i].item(),z=z[i].item()) for i in z.abs().topk(8).indices.tolist()]
    layer.update(edges=edges,total=z.sum().item(),actual=out[0,-1,0].item())
for b in m.model.layers:b.register_forward_hook(hook)
# FFN inputs are available before the enclosing block returns.
xs=[]
for b in m.model.layers:
    b.mlp.down_proj.register_forward_hook(lambda mod,args,out:xs.append((mod,args,out)))
ans=[]
torch.set_num_threads(4)
with torch.inference_mode():
 for j in range(len(ans),100):
    layers=[];xs=[]
    logits=m(torch.tensor([ids+ans]),last_only=True)[0,-1].float()
    for l,(mod,args,out) in zip(layers,xs):
        ffn(l,mod,args,out)
    scores,idx=logits.softmax(0).topk(5)
    token=idx[0].item()
    if token not in m.cfg.eos_token_id:ans.append(token)
    data['steps'].append(dict(layers=layers,top=[(i,t.id_to_token(i),v) for i,v in zip(idx.tolist(),scores.tolist())],text=t.decode(ans)))
    print(j,token,t.decode(ans),flush=True)
    if token in m.cfg.eos_token_id or t.decode(ans).endswith('입니다.'):break
(root/'trace.json').write_text(json.dumps(data,ensure_ascii=False))
