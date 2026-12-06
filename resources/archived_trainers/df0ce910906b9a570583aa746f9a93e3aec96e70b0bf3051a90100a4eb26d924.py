"""Float32 OpenLLaMA inference with one decoder layer resident at a time."""
import torch
from torch.nn import functional as F


@torch.inference_mode()
def embeddings(path, texts, device, batch, batches_per_group=24, *, return_tokens=False):
    from transformers import LlamaConfig, LlamaModel, LlamaTokenizer
    from transformers.masking_utils import create_causal_mask
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    tokenizer = LlamaTokenizer.from_pretrained(str(path), local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    config = LlamaConfig.from_pretrained(str(path), local_files_only=True)
    with torch.device("meta"):
        model = LlamaModel(config).float().eval()
    # The resident HF model builds the frequencies on the CPU before moving them to the GPU.
    rotary = LlamaRotaryEmbedding(config, device="cpu").to(device)
    source = torch.load(path / "pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True)

    def load_module(module, prefix):
        weights = {key: source[f"model.{prefix}.{key}"].to(device=device, dtype=torch.float32)
                   for key in module.state_dict()}
        module.load_state_dict(weights, strict=True, assign=True)

    load_module(model.norm, "norm")
    results = []
    group_size = batch * batches_per_group
    for start in range(0, len(texts), group_size):
        group = []
        end = min(len(texts), start + group_size)
        for i in range(start, end, batch):
            tokens = tokenizer(texts[i:min(i+batch, end)], padding=True, truncation=True,
                               max_length=config.max_position_embeddings, return_tensors="pt")
            hidden = F.embedding(tokens.input_ids, source["model.embed_tokens.weight"]).to(device, torch.float32)
            mask = tokens.attention_mask.to(device)
            pos = torch.arange(hidden.shape[1], device=device)
            ids = pos.unsqueeze(0)
            causal = create_causal_mask(config=config, input_embeds=hidden, attention_mask=mask,
                                        cache_position=pos, past_key_values=None, position_ids=ids)
            forward_args = dict(attention_mask=causal, position_ids=ids, cache_position=pos,
                                position_embeddings=rotary(hidden, ids))
            group.append((hidden, mask, forward_args))
        for j, layer in enumerate(model.layers):
            load_module(layer, f"layers.{j}")
            for i, (hidden, mask, args) in enumerate(group):
                group[i] = (layer(hidden, **args), mask, args)
            layer.to("meta")
        for hidden, mask, _ in group:
            hidden = model.norm(hidden)
            if return_tokens:
                results.extend(row[valid.bool()].cpu() for row, valid in zip(hidden, mask))
            else:
                mask = mask.unsqueeze(-1)
                results.append(((hidden * mask).sum(1) / mask.sum(1)).cpu())
    return results if return_tokens else torch.cat(results)


pooled_embeddings = embeddings
