import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import sys, math, torch
from vlm_score import answer_token_ids, scores_from_logits, Scorer, YES, NO
class Tok:
    vocab = {"Yes": 5, "yes": 6, " Yes": 7, "No": 8, "no": 9, " No": 10}
    def encode(self, s, add_special_tokens=False):
        return [self.vocab[s]] if s in self.vocab else [1, 2]       # unknown variants split into 2 tokens
tok = Tok()
assert answer_token_ids(tok, YES) == [5, 6, 7] and answer_token_ids(tok, NO) == [8, 9, 10]
V = 50
# case 1: known probabilities. yes ids carry 0.3+0.1, no ids 0.2; rest spread
p = torch.full((V,), 0.4 / (V - 4)); p[5], p[6], p[8], p[7] = 0.3, 0.1, 0.2, 0.0
p[7] = 1e-12; p = p / p.sum(); logits = torch.log(p)
s = scores_from_logits(logits, [5, 6, 7], [8, 9, 10], topk=20)
assert abs(s["p_yes"] - (p[5] + p[6]).item()) < 1e-6, s                 # id 7 (tiny) is outside top-20 -> excluded
assert abs(s["p"] - (p[5] + p[6]) / (p[5] + p[6] + p[8])) < 1e-6
assert abs(s["margin"] - (math.log(p[5] + p[6]) - math.log(p[8]))) < 1e-6
assert s["mass_full"] >= s["mass"] and s["top1"] == 5
# case 2: logits are invariant to an additive constant
s2 = scores_from_logits(logits + 7.0, [5, 6, 7], [8, 9, 10]); assert abs(s2["p"] - s["p"]) < 1e-6
# case 3: Scorer end to end with a fake processor/model, including dtype casting and non-finite guard
class Proc:
    tokenizer = tok
    def apply_chat_template(self, msgs, **kw):
        assert kw["add_generation_prompt"] and kw["return_dict"]
        assert msgs[-1]["content"][0]["type"] == "image"
        return {"input_ids": torch.tensor([[1, 2, 3]]), "pixel_values": torch.zeros(1, 3, 4, 4, dtype=torch.float32)}
class Model(torch.nn.Module):
    def __init__(self, logits):
        super().__init__(); self.w = torch.nn.Parameter(torch.zeros(1, dtype=torch.float16)); self.l = logits
    def forward(self, input_ids, pixel_values, logits_to_keep=0):
        assert logits_to_keep == 1                                     # only the last position is computed
        assert pixel_values.dtype == torch.float16                     # floats cast to the model dtype
        return type("O", (), {"logits": self.l[None, None].repeat(1, 3, 1)})()
sc = Scorer(Model(logits), Proc()); r = sc.score(object())
assert abs(r["p"] - s["p"]) < 1e-6
bad = logits.clone(); bad[0] = float("nan")
try: Scorer(Model(bad), Proc()).score(object()); raise SystemExit("nan not caught")
except FloatingPointError: pass
print("vlm_score tests passed")

# input_device: offloaded (meta) parameters first must be skipped
from vlm_score import input_device, PROMPTS
class Off(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.a = torch.nn.Linear(2, 2, device="meta"); self.b = torch.nn.Linear(2, 2)
assert input_device(Off()).type == "cpu"
assert set(PROMPTS) == {"ptx", "ptx_para2", "ptx_para3", "tube", "ptx_grounded"} and all("yes or no" in v for v in PROMPTS.values())
print("input_device / PROMPTS ok")
