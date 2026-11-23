import time, torch, torchvision

model = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT
).eval()

def bench(model, device, batch, runs=50, warmup=10):
    m = model.to(device)
    x = torch.randn(batch, 3, 224, 224, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            m(x)
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(runs):
            m(x)
        if device == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1000

for batch in (1, 8, 32):
    cpu = bench(model, "cpu", batch)
    gpu = bench(model, "cuda", batch)
    print(f"batch {batch:>2}: CPU {cpu:8.2f} ms | GPU {gpu:7.2f} ms")
