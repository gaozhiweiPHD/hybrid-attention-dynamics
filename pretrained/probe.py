import csv,json,sys
from pathlib import Path
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

@torch.inference_mode()
def main(name):
    tokenizer=Tokenizer.from_file('tokenizer.json')
    articles=[]
    for line in Path('test.txt').read_text().splitlines():
        line=line.strip()
        if line.startswith('= ') and line.endswith(' =') and not line.startswith('= ='):
            articles.append([])
        elif articles and line and not line.startswith('='):
            articles[-1].append(line)
    passages=[]
    for article in articles:
        ids=tokenizer.encode(' '.join(article),add_special_tokens=False).ids
        if len(ids)>=256: passages.append(ids[:256])
        if len(passages)==16: break
    assert len(passages)==16
    Path('input_ids.json').write_text(json.dumps(passages))
    cfg=MambaConfig(**json.loads(Path(name,'config.json').read_text()))
    model=MambaLMHeadModel(cfg,device='cuda',dtype=torch.bfloat16).eval()
    state=torch.load(Path(name,'pytorch_model.bin'),map_location='cpu',weights_only=True,mmap=True)
    model.load_state_dict(state,strict=True)
    del state
    for block in model.backbone.layers:
        if hasattr(block.mixer,'use_mem_eff_path'): block.mixer.use_mem_eff_path=False
    logs=[]
    losses=[]
    def record(x,layer):
        z=F.normalize(x.float(),dim=-1)
        g=z@z.transpose(1,2)
        s=torch.linalg.eigvalsh(g)[:,-2:].clamp_min(0).sqrt()
        cos=(g.abs().sum((1,2))-g.diagonal(dim1=1,dim2=2).sum(1))/(256*255)
        for j, (s2,s1) in enumerate(s.tolist()): logs.append([start+j,layer,s1,s2,s2/s1,cos[j].item()])
    model.backbone.embedding.register_forward_hook(lambda m,a,o:record(o,0))
    for i,b in enumerate(model.backbone.layers,1):
        b.register_forward_hook(lambda m,a,o,k=i:record(o[0].float()+o[1].float(),k))
    for start in range(0,16,2):
        x=torch.tensor(passages[start:start+2],device='cuda');logits=model(x).logits
        losses.append(F.cross_entropy(logits[:,:-1].float().flatten(0,1),x[:,1:].flatten()).item()); print(name,start,losses[-1],flush=True)
    with open(name+'.csv','w') as f:
        w=csv.writer(f);w.writerow(['passage','layer','s1','s2','ratio','cos']);w.writerows(logs)
    print('NLL',sum(losses)/len(losses),flush=True)

main(sys.argv[1])