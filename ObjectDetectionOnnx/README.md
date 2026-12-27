# Object detection with an ONNX model

Download the model `resnet152-v1-7.onnx` from [this page](https://github.com/onnx/models/tree/main/validated/vision/classification/resnet).

MD5:

```text
0a16b87d6c9e0e21528773def0410203  ./resnet152-v1-7.onnx
```

Put the file in this folder, then run:

```sh
dotnet run -- Images/cat.jpg
```
