"""Export trained MalariaNet weights to ONNX so the API can run on a small CPU server without PyTorch.

Usage:  python export_onnx.py best_resnet18_malaria.pth malaria_resnet18.onnx

The exported model returns two outputs:
  logits: class scores [Parasitized, Uninfected]
  cams:   class activation maps from the last conv block (7x7 per class).
For ResNet18 (global average pooling then one linear layer) these maps are equal to Grad-CAM.
"""
import sys

import torch
import torch.nn as nn
from torchvision import models


class Exported(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        logits = n.fc(x.mean(dim=(2, 3)))
        cams = torch.einsum("kc,bchw->bkhw", n.fc.weight, x)
        return logits, cams


def main(weights, out):
    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 2)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.eval()
    model = Exported(net).eval()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(model, dummy, out, input_names=["image"], output_names=["logits", "cams"],
                      opset_version=17, dynamo=False)

    try:  # check the ONNX file gives the same answers as PyTorch
        import onnxruntime as ort
        sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
        got_logits, got_cams = sess.run(None, {"image": dummy.numpy()})
        with torch.no_grad():
            want_logits, want_cams = model(dummy)
        print("max logits difference:", abs(got_logits - want_logits.numpy()).max())
        print("max cams difference:", abs(got_cams - want_cams.numpy()).max())
    except ImportError:
        print("onnxruntime not installed, skipped the check")
    print("Saved", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
