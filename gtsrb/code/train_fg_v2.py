"""Train Models F (partial-conv U-Net) and G (ViT) with exactly the A-E protocol.
Same flags as train_all_models_v2.py:  python train_fg_v2.py --seed 42 --suffix _v2 [--resume] [--only F G]
Must sit in the same folder as train_all_models_v2.py and fg_models_v2.py."""
try:
    import train_from_mid as T          # copy of train_all_models_v2.py that has --resume
except ImportError:
    import train_all_models_v2 as T     # original: no --resume flag
import fg_models_v2 as B

_orig = T.train_model
_state = {"arch": None}


def _train(cfg, tr, va):
    _state["arch"] = cfg["arch"]
    return _orig(cfg, tr, va)


T.train_model = _train
T.UNet = lambda in_ch=5, out_ch=3: B.build(_state["arch"], in_ch, out_ch)   # train_model builds non-'advanced' models through T.UNet
T.MODELS = B.MODELS_FG

if __name__ == "__main__":
    T.main()
