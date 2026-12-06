"""Figure 7 patch classifier using the BERT transformer stack described in appendix B.4.4."""
import hashlib

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import BertConfig
from transformers.models.bert.modeling_bert import BertEncoder

class PatchClassifier(nn.Module):
    def __init__(self, config, classes, seed, device, encoder_file=None):
        super().__init__()
        width = config.hidden_size
        config.is_decoder = False
        config._attn_implementation = "sdpa"
        # Initialize every image-side parameter before the scratch/text choice can consume random numbers.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.patch = nn.Conv2d(3,width,kernel_size=16,stride=16)
            self.cls = nn.Parameter(torch.empty(1,1,width))
            self.position = nn.Parameter(torch.empty(1,197,width))
            self.dropout = nn.Dropout(.1)
            self.head = nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,classes))
            nn.init.normal_(self.cls,std=.02)
            nn.init.normal_(self.position,std=.02)
            if encoder_file is None:
                self.encoder = BertEncoder(config)
                for module in self.encoder.modules():
                    if isinstance(module,nn.Linear):
                        nn.init.normal_(module.weight,std=config.initializer_range)
                        nn.init.zeros_(module.bias)
                    elif isinstance(module,nn.LayerNorm):
                        nn.init.ones_(module.weight)
                        nn.init.zeros_(module.bias)
            else:
                with torch.device("meta"):
                    self.encoder = BertEncoder(config)
                with safe_open(str(encoder_file),framework="pt",device="cpu") as weights:
                    prefix = "bert.encoder."
                    tensors = {name[len(prefix):].replace(".gamma",".weight").replace(".beta",".bias"):
                               weights.get_tensor(name) for name in weights.keys() if name.startswith(prefix)}
                    self.encoder.load_state_dict(tensors,strict=True,assign=True)
        self.to(device)
        self.encoder.requires_grad_(False)

    def tokens(self,images):
        if tuple(images.shape[1:])!=(3,224,224):
            raise ValueError("Figure 7 requires 224 × 224 RGB patches of size 16")
        patches = self.patch(images).flatten(2).transpose(1,2)
        return self.dropout(torch.cat((self.cls.expand(len(images),-1,-1),patches),dim=1) + self.position)

    def forward(self,images):
        hidden = self.tokens(images)
        for layer in self.encoder.layer:
            if self.training and torch.is_grad_enabled():
                hidden = checkpoint(layer,hidden,use_reentrant=False)[0]
            else:
                hidden = layer(hidden)[0]
        return self.head(hidden[:,0])

    def image_state(self):
        return {k:v for k,v in self.state_dict().items() if not k.startswith("encoder.")}

    def restore(self, saved):
        if set(saved["image"]) != set(self.image_state()):
            raise ValueError("Missing Figure 7 image-side parameter")
        self.load_state_dict(saved["image"],strict=False)
        if "encoder" in saved:
            self.encoder.load_state_dict(saved["encoder"],strict=True)


def make(initialization,seed,device):
    from .language_features import model_files
    path,hashes = model_files("bert")
    cfg = BertConfig.from_pretrained(str(path),local_files_only=True)
    if (cfg.hidden_size,cfg.num_hidden_layers,cfg.num_attention_heads,cfg.is_decoder)!=(1024,24,16,False):
        raise ValueError("Expected the public BERT-Large uncased bidirectional stack")
    model = PatchClassifier(cfg,1000,seed,device,path/"model.safetensors" if initialization=="bert" else None)
    return model,hashes


def tensor_digest(state):
    sha = hashlib.sha256()
    for name,tensor in sorted(state.items()):
        sha.update(name.encode())
        sha.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


@torch.inference_mode()
def verify_forward(model,images):
    model.eval()
    patches = F.unfold(images,kernel_size=16,stride=16).transpose(1,2)
    patches = F.linear(patches,model.patch.weight.flatten(1),model.patch.bias)
    seq = torch.cat((model.cls.expand(len(images),-1,-1),patches),1) + model.position
    native = model.tokens(images)
    torch.testing.assert_close(native,seq,rtol=2e-4,atol=1e-5)
    reference = model.head(model.encoder(native,attention_mask=None,return_dict=True).last_hidden_state[:,0])
    observed = model(images)
    torch.testing.assert_close(reference,observed,rtol=2e-4,atol=1e-5)
    return dict(tokens=native.shape[1], patch_error=float((native-seq).abs().max()),
                logit_error=float((reference-observed).abs().max()), output_classes=observed.shape[1])
