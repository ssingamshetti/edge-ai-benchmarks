import time, torch, torchvision
from torchvision import transforms, datasets

# Imagenette folder name -> ImageNet-1k class index
WNID_TO_IDX = {
    "n01440764": 0, "n02102040": 217, "n02979186": 482,
    "n03000684": 491, "n03028079": 497, "n03394916": 566,
    "n03417042": 569, "n03425413": 571, "n03445777": 574,
    "n03888257": 701,
}

tfm = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
ds = datasets.ImageFolder("imagenette2-160/val", transform=tfm)
MAP = torch.tensor([WNID_TO_IDX[c] for c in ds.classes])
loader = torch.utils.data.DataLoader(ds, batch_size=64, num_workers=2)

def load():
    return torchvision.models.resnet18(
        weights=torchvision.models.ResNet18_Weights.DEFAULT).eval()

def accuracy(model, dtype):
    model = model.to("cuda", dtype)
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to("cuda", dtype)).argmax(1).cpu()
            correct += (pred == MAP[y]).sum().item()
    return 100 * correct / len(ds)

def latency(model, dtype, runs=100, warmup=20):
    model = model.to("cuda", dtype)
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

for name, dtype in (("FP32", torch.float32), ("FP16", torch.float16)):
    m = load()
    size = sum(p.numel() * (4 if dtype == torch.float32 else 2)
               for p in m.parameters()) / 1e6
    print(f"{name}: acc {accuracy(m, dtype):.2f}% | "
          f"latency {latency(m, dtype):.2f} ms | size {size:.1f} MB")
