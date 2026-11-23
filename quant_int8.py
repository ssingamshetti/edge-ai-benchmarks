import os, time, numpy as np, onnx, onnxruntime as ort, torch
from onnxruntime.quantization import (quantize_static, CalibrationDataReader,
                                      QuantFormat, QuantType)
from torchvision import transforms, datasets

WNID_TO_IDX = {
    "n01440764": 0, "n02102040": 217, "n02979186": 482,
    "n03000684": 491, "n03028079": 497, "n03394916": 566,
    "n03417042": 569, "n03425413": 571, "n03445777": 574,
    "n03888257": 701,
}
tfm = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val = datasets.ImageFolder("imagenette2-160/val", transform=tfm)
train = datasets.ImageFolder("imagenette2-160/train", transform=tfm)
MAP = np.array([WNID_TO_IDX[c] for c in val.classes])
loader = torch.utils.data.DataLoader(val, batch_size=64, num_workers=2)

# Single-file FP32 model (embeds the external weights)
onnx.save(onnx.load("resnet18.onnx"), "resnet18_fp32.onnx")

class Reader(CalibrationDataReader):
    def __init__(self, n=200):
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(train), generator=g)[:n].tolist()
        self.data = iter([{"input": train[i][0].unsqueeze(0).numpy()}
                          for i in idx])
    def get_next(self):
        return next(self.data, None)

quantize_static("resnet18_fp32.onnx", "resnet18_int8.onnx", Reader(),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8, per_channel=True)

def evaluate(path):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    correct = 0
    for x, y in loader:
        x = x.numpy()
        preds = [sess.run(None, {"input": x[i:i+1]})[0].argmax()
                 for i in range(len(x))]
        correct += (np.array(preds) == MAP[y.numpy()]).sum()
    return 100 * correct / len(val), sess

def latency(sess, runs=100, warmup=20):
    x = np.random.randn(1, 3, 224, 224).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    t = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {"input": x})
    return (time.perf_counter() - t) / runs * 1000

for name, path in (("FP32", "resnet18_fp32.onnx"),
                   ("INT8", "resnet18_int8.onnx")):
    acc, sess = evaluate(path)
    print(f"{name}: acc {acc:.2f}% | CPU latency {latency(sess):.2f} ms | "
          f"size {os.path.getsize(path)/1e6:.1f} MB")
