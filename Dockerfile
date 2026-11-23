FROM python:3.12-slim
RUN pip install --no-cache-dir onnxruntime numpy
WORKDIR /app
COPY resnet18_int8.onnx infer_int8.py ./
CMD ["python", "infer_int8.py"]
