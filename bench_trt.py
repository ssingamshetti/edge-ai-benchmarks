import copy, time, torch, torchvision, tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
runtime = trt.Runtime(logger)

def trt_run(path, dtype, runs=200, warmup=50):
    with open(path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    ctx = engine.create_execution_context()
    x = torch.randn(1, 3, 224, 224, device="cuda", dtype=dtype)
    y = torch.empty(1, 1000, device="cuda", dtype=dtype)
    ctx.set_tensor_address("input", x.data_ptr())
    ctx.set_tensor_address("logits", y.data_ptr())
    s = torch.cuda.current_stream().cuda_stream
    for _ in range(warmup):
        ctx.execute_async_v3(s)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(runs):
        ctx.execute_async_v3(s)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1000, x, y

def torch_ms(model, dtype, runs=200, warmup=50):
    x = torch.randn(1, 3, 224, 224, device="cuda", dtype=dtype)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(runs):
            model(x)
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1000

m32 = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT).eval().cuda()
m16 = copy.deepcopy(m32).half()

print(f"PyTorch FP32: {torch_ms(m32, torch.float32):.2f} ms")
print(f"PyTorch FP16: {torch_ms(m16, torch.float16):.2f} ms")

for name, path, dtype in (
        ("TRT FP32", "resnet18_fp32.engine", torch.float32),
        ("TRT FP16", "resnet18_fp16.engine", torch.float16)):
    ms, x, y = trt_run(path, dtype)
    with torch.no_grad():
        ref = m32(x.float())
    diff = (ref - y.float()).abs().max().item()
    same = ref.argmax().item() == y.argmax().item()
    print(f"{name}: {ms:.2f} ms | max diff {diff:.4f} | same top-1: {same}")
