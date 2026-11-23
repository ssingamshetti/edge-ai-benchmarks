import os, torch, torchvision, tensorrt as trt

def export_fp16(path):
    m = torchvision.models.resnet18(
        weights=torchvision.models.ResNet18_Weights.DEFAULT
    ).eval().to("cuda", torch.float16)
    x = torch.randn(1, 3, 224, 224, device="cuda", dtype=torch.float16)
    torch.onnx.export(m, (x,), path,
                      input_names=["input"], output_names=["logits"])

def build(onnx_path, engine_path):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("ONNX parse failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 29)
    data = builder.build_serialized_network(network, config)
    with open(engine_path, "wb") as f:
        f.write(data)
    print(f"{engine_path}: {os.path.getsize(engine_path)/1e6:.1f} MB")

export_fp16("resnet18_fp16.onnx")
build("resnet18.onnx", "resnet18_fp32.engine")        # FP32 model from Step 2
build("resnet18_fp16.onnx", "resnet18_fp16.engine")
