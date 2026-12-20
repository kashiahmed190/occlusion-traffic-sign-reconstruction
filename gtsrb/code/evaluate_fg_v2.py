"""Evaluate A-E together with F and G on the same 1,368 test samples (same metrics, photo bootstraps, paired differences).
python evaluate_fg_v2.py --suffix _v2 --out eval_fg_v2 --ref E
For another seed: --suffix _v2_s43 --out eval_fg_v2_s43"""
import torch
import evaluate_test_v2 as E
import fg_models_v2 as B

T = E.T
_orig_load = E.load_model


def load_model(cfg, ckpt_path):
    if cfg["arch"] not in ("pconv", "vit"):
        return _orig_load(cfg, ckpt_path)
    m = B.build(cfg["arch"], cfg["in_ch"], 3)
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(ckpt_path, map_location="cpu")
    m.load_state_dict(ck["model_state_dict"])
    return m.to(T.DEVICE).eval(), int(ck.get("epoch", -1))


E.load_model = load_model
T.MODELS = list(T.MODELS) + B.MODELS_FG

if __name__ == "__main__":
    E.main()
