"""Llama-3.1-8B NF4 QVO classifier, adapted from V12C. Never load LM head."""
import math
from v13a_ngram_fusion import check
from v12b_full import tokenize
def make_model(torch, backbone, args):
    nn=torch.nn
    F=torch.nn.functional
    for p in backbone.parameters():
        p.requires_grad_(False)

    class LoRALinear(nn.Module):
        def __init__(self,base):
            super().__init__()
            self.base=base
            self.a=nn.Linear(base.in_features,args.rank,bias=False,dtype=torch.float32)
            self.b=nn.Linear(args.rank,base.out_features,bias=False,dtype=torch.float32)
            nn.init.kaiming_uniform_(self.a.weight,a=math.sqrt(5))
            nn.init.zeros_(self.b.weight)
            self.drop=nn.Dropout(.05)
            self.scale=16./args.rank

        def forward(self,x):
            original=self.base(x)
            update=self.b(self.a(self.drop(x).float()))
            return original+(update*self.scale).to(original.dtype)

    matches=[(name,mod) for name,mod in backbone.named_modules()
             if name.rsplit(".",1)[-1] in ("q_proj","v_proj","o_proj") and isinstance(mod,nn.Linear)]
    if len(matches)!=96 or backbone.config.num_hidden_layers!=32:
        raise ValueError("Expected Llama-3.1-8B with 96 Q/V/O projections")
    for name,mod in matches:
        parent,key=name.rsplit(".",1)
        setattr(backbone.get_submodule(parent),key,LoRALinear(mod))
    backbone.config.use_cache=False
    # Newer Transformers supports nonreentrant checkpointing; fallback for old
    # local installs. Input gradients are needed by reentrant checkpointing.
    if not args.no_checkpoint:
        try:
            backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant":False})
        except TypeError:
            backbone.gradient_checkpointing_enable()
        if hasattr(backbone,"enable_input_require_grads"):
            backbone.enable_input_require_grads()

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone=backbone
            hidden=backbone.config.hidden_size
            self.head=nn.Sequential(nn.LayerNorm(3*hidden),nn.Dropout(.15),
                                    nn.Linear(3*hidden,3))
        def forward(self,input_ids,attention_mask):
            out=self.backbone(input_ids=input_ids,attention_mask=attention_mask,
                              output_hidden_states=True,use_cache=False,return_dict=True)
            mask=attention_mask.unsqueeze(-1).float()
            pooled=[]
            for h in (out.hidden_states[8],out.hidden_states[16],out.last_hidden_state):
                z=(h.float()*mask).sum(1)/mask.sum(1).clamp_min(1.)
                pooled.append(F.normalize(z,dim=1)*math.sqrt(z.shape[-1]))
            return self.head(torch.cat(pooled,dim=1))

    return Classifier(),len(matches)


def load_model(torch,backbone_path,args):
    import bitsandbytes as bnb
    from transformers import AutoModel,BitsAndBytesConfig
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    backbone=AutoModel.from_pretrained(str(backbone_path),local_files_only=True,
        torch_dtype=torch.bfloat16,quantization_config=quant,device_map={"":0},
        low_cpu_mem_usage=True,attn_implementation="sdpa")
    check((backbone.config.model_type,backbone.config.num_hidden_layers,backbone.config.hidden_size)==("llama",32,4096),"Wrong Llama architecture")
    # Verify installation actually used CUDA NF4. Never silently offload.
    check(getattr(backbone,"is_loaded_in_4bit",False),"4-bit load failed")
    check(all(p.device.type=="cuda" for p in backbone.parameters()),"Unexpected CPU offload")
    targets=[m for n,m in backbone.named_modules()
             if n.rsplit(".",1)[-1] in ("q_proj","v_proj","o_proj")]
    check(len(targets)==96 and all(isinstance(m,bnb.nn.Linear4bit) for m in targets),
          "Expected 96 quantized Q/V/O projections")
    check(all(isinstance(m,torch.nn.Linear) for m in targets),
          "Installed Linear4bit incompatible with existing LoRA wrapper")
    model,count=make_model(torch,backbone,args)
    check(count==96,"Unexpected LoRA module count")
    # Quantized backbone is already on CUDA: move ONLY new FP32 trainable modules.
    # Do not call model.to() on the entire quantized model.
    model.head.to("cuda")
    for m in model.backbone.modules():
        if hasattr(m,"base") and isinstance(m.base,bnb.nn.Linear4bit) and hasattr(m,"a") and hasattr(m,"b"):
            m.a.to("cuda")
            m.b.to("cuda")
    check(all(p.device.type=="cuda" for p in model.parameters()),"Adapter placement mismatch")
    check(all(not m.weight.requires_grad for m in targets),"Quantized weights must be frozen")
    return model,count
