"""First-token Yes/No scoring for generative VLMs (protocol of arXiv 2611.14975).

For each image we run one forward pass on the chat prompt and read the next-token distribution:
  P(yes) = sum of probabilities of single-token "yes" variants that appear in the top-k (default 20); same for "no".
  p      = P(yes) / (P(yes) + P(no))        normalised score in [0, 1]
  margin = log P(yes) - log P(no)
  mass   = P(yes) + P(no)                   how much of the distribution is a yes/no answer at all
Full-vocabulary sums (no top-k cut) are stored as well, as a robustness check.
"""
import math
import numpy as np, torch

YES = ["Yes", "yes", "YES", " Yes", " yes", " YES"]
NO = ["No", "no", "NO", " No", " no", " NO"]

MODELS = {   # HF ids: confirm each on huggingface.co before running (MedGemma repos are gated)
    "medgemma-1.5-4b": dict(repo="google/medgemma-1.5-4b-it"),
    "medgemma-1-4b": dict(repo="google/medgemma-4b-it"),
    "lingshu-7b": dict(repo="lingshu-medical-mllm/Lingshu-7B"),
    "qwen2.5-vl-7b": dict(repo="Qwen/Qwen2.5-VL-7B-Instruct"),
}
SYSTEM = "You are an expert radiologist."
PROMPT = "Is there a pneumothorax in this chest X-ray? Answer with yes or no."
PROMPTS = {
    "ptx": PROMPT,                                                                       # primary (pre-registered)
    "ptx_para2": "Does this chest radiograph show a pneumothorax? Answer yes or no.",   # paraphrases: prompt-sensitivity spread
    "ptx_para3": "Look at this chest X-ray. Is a pneumothorax present? Reply with only yes or no.",
    "tube": "Is there a chest tube (chest drain) in this chest X-ray? Answer with yes or no.",   # can the model see the drain?
    "ptx_grounded": ("Judge only the lung edges and the pleural space, and ignore tubes, lines and other devices. "
                     "Is there a pneumothorax in this chest X-ray? Answer with yes or no."),   # RQ4 zero-cost fix
}

def answer_token_ids(tokenizer, variants):
    """Ids of variants that are exactly one token; multi-token variants are skipped (their first piece is ambiguous)."""
    ids = set()
    for v in variants:
        t = tokenizer.encode(v, add_special_tokens=False)
        if len(t) == 1: ids.add(int(t[0]))
    return sorted(ids)

def build_messages(image, prompt=PROMPT, system=SYSTEM):
    msgs = [] if system is None else [{"role": "system", "content": [{"type": "text", "text": system}]}]
    msgs.append({"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]})
    return msgs

def scores_from_logits(logits, yes_ids, no_ids, topk=20):
    logp = torch.log_softmax(logits.float(), dim=-1)
    top = set(torch.topk(logp, topk).indices.tolist())
    def mass(ids, restrict):
        return float(sum(math.exp(logp[i].item()) for i in ids if (i in top or not restrict)))
    py, pn = mass(yes_ids, True), mass(no_ids, True)
    py_full, pn_full = mass(yes_ids, False), mass(no_ids, False)
    tot = py + pn
    return dict(p=py / tot if tot > 0 else float("nan"),
                margin=(math.log(py) - math.log(pn)) if (py > 0 and pn > 0) else float("nan"),
                mass=tot, p_yes=py, p_no=pn,
                p_full=py_full / (py_full + pn_full), mass_full=py_full + pn_full,
                top1=int(torch.argmax(logp).item()))

def input_device(model):
    """Device for the inputs. With device_map="auto" and CPU offload, offloaded weights sit on 'meta'; skip those."""
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    raise RuntimeError("all parameters are on the meta device")

class Scorer:
    def __init__(self, model, processor, prompt=PROMPT, system=SYSTEM, topk=20):
        self.model, self.proc, self.prompt, self.system, self.topk = model, processor, prompt, system, topk
        tok = getattr(processor, "tokenizer", processor)
        self.yes_ids, self.no_ids = answer_token_ids(tok, YES), answer_token_ids(tok, NO)
        if not self.yes_ids or not self.no_ids:
            raise ValueError(f"no single-token yes/no variants: yes={self.yes_ids} no={self.no_ids}")
        self.tok = tok

    def inputs(self, image):
        x = self.proc.apply_chat_template(build_messages(image, self.prompt, self.system), add_generation_prompt=True,
                                          tokenize=True, return_dict=True, return_tensors="pt")
        dev = input_device(self.model); dt = getattr(self.model, "dtype", None) or next(self.model.parameters()).dtype
        return {k: (v.to(dev, dtype=dt) if torch.is_floating_point(v) else v.to(dev)) if torch.is_tensor(v) else v
                for k, v in x.items()}

    @torch.no_grad()
    def score(self, image):
        out = self.model(**self.inputs(image), logits_to_keep=1)   # only the last position's logits (saves ~0.5 GB on 7B models)
        logits = out.logits[0, -1]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("non-finite logits: use a wider dtype (fp32 or bf16) for this model")
        return scores_from_logits(logits, self.yes_ids, self.no_ids, self.topk)
