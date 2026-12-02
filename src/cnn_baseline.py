"""Phase 0 / RQ1 baseline: TorchXRayVision DenseNet-121 pneumothorax output, same interface as vlm_score.Scorer.

Weights: 'densenet121-res224-chex' (CheXpert only; never saw NIH ChestX-ray14, so no exposure to SIIM images) is the
primary baseline. 'densenet121-res224-all' includes NIH data, so it may have seen the SIIM images; reference only.
Outputs are torchxrayvision's operating-point-normalised scores (0.5 = the model's threshold), not calibrated
probabilities, so use them for AUROC and paired shifts, not ECE.
"""
import numpy as np, torch, torchvision
import torchxrayvision as xrv

class CNNScorer:
    def __init__(self, weights="densenet121-res224-chex", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = xrv.models.DenseNet(weights=weights).eval().to(self.device)
        self.k = self.model.pathologies.index("Pneumothorax")
        self.tf = torchvision.transforms.Compose([xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)])

    @torch.no_grad()
    def score(self, image):
        a = np.asarray(image.convert("L"), np.float32)
        x = torch.from_numpy(self.tf(xrv.datasets.normalize(a, 255)[None]))[None].to(self.device)
        p = float(self.model(x)[0, self.k].item())
        return dict(p=p, margin=float("nan"), mass=1.0)
