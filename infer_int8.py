import os, time, resource
import numpy as np, onnxruntime as ort

threads = int(os.environ.get("THREADS", "0"))
so = ort.SessionOptions()
if threads:
    so.intra_op_num_threads = threads
sess = ort.InferenceSession("resnet18_int8.onnx", so,
                            providers=["CPUExecutionProvider"])
x = np.random.randn(1, 3, 224, 224).astype(np.float32)

for _ in range(20):
    sess.run(None, {"input": x})
times = []
for _ in range(200):
    t = time.perf_counter()
    sess.run(None, {"input": x})
    times.append((time.perf_counter() - t) * 1000)
times = np.array(times)

peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(f"threads={threads or 'default'} | median {np.median(times):.2f} ms | "
      f"p95 {np.percentile(times, 95):.2f} ms | peak RSS {peak_mb:.0f} MB")
