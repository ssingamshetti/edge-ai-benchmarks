import time
import numpy as np
import onnx
import onnxruntime as ort
import torch, torchvision

model = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT
).eval()
x = torch.randn(1, 3, 224, 224)

# 1. Export
torch.onnx.export(model, (x,), "resnet18.onnx",
                  input_names=["input"], output_names=["logits"])
onnx.checker.check_model(onnx.load("resnet18.onnx"))
print("ONNX model is valid")

# 2. Correctness: PyTorch vs ONNX Runtime
sess = ort.InferenceSession("resnet18.onnx",
                            providers=["CPUExecutionProvider"])
with torch.no_grad():
    ref = model(x).numpy()
out = sess.run(None, {"input": x.numpy()})[0]
print("max abs diff:", np.abs(ref - out).max())
np.testing.assert_allclose(ref, out, rtol=1e-3, atol=1e-4)
print("Outputs match")

# 3. Speed (CPU, batch 1)
def bench(fn, runs=50, warmup=10):
    for _ in range(warmup):
        fn()
    t = time.perf_counter()
    for _ in range(runs):
        fn()
    return (time.perf_counter() - t) / runs * 1000

xn = x.numpy()
with torch.no_grad():
    print(f"PyTorch CPU: {bench(lambda: model(x)):.2f} ms")
print(f"ORT CPU:     {bench(lambda: sess.run(None, {'input': xn})):.2f} ms")
