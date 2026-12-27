# TensorFlow training

## Dependencies

⚠️ ML.NET 5 and 6 need TensorFlow **2.11.4**; ML.NET 2 and 3 need **2.3.1**.

```xml
<PackageReference Include="Microsoft.ML" Version="6.0.0" />
<PackageReference Include="Microsoft.ML.ImageAnalytics" Version="6.0.0" />
<PackageReference Include="Microsoft.ML.Vision" Version="6.0.0" />
<PackageReference Include="SciSharp.TensorFlow.Redist" Version="2.11.4" />
```

On an NVIDIA GPU use `SciSharp.TensorFlow.Redist-Linux-GPU` instead (tried with 2.3.1 only).

## Models

```csharp
using Microsoft.ML.Data;

public class ImageData
{
    public string ImagePath { get; set; }

    public string Label { get; set; }
}

public class ModelOutput : ImageData
{
    [ColumnName("PredictedLabelValue")]
    public string PredictedLabel { get; set; }

    [ColumnName("Score")]
    public float[] Score { get; set; }
}
```

## Training code

```csharp
using Microsoft.ML;

MLContext mlContext = new MLContext(seed: 1);

IEnumerable<ImageData> images = Directory.GetFiles(
            "training_images", "*",
            searchOption: SearchOption.AllDirectories
        )
        .Select(file => new ImageData()
        {
            ImagePath = file,
            Label = Directory.GetParent(file).Name
        });

Console.WriteLine($"Images: {images.Count()}");

IDataView imageData = mlContext.Data.LoadFromEnumerable(images);

var preprocessingPipeline = mlContext.Transforms.Conversion.MapValueToKey(
        inputColumnName: "Label",
        outputColumnName: "LabelAsKey")
    // .Append(mlContext.Transforms.LoadImages(
    //     outputColumnName: "Image",
    //     imageFolder: "training_images",
    //     inputColumnName: "ImagePath"))
    // .Append(mlContext.Transforms.ResizeImages(
    //     outputColumnName: "Image",
    //     imageWidth: 320,
    //     imageHeight: 320,
    //     inputColumnName: "Image"))
    .Append(mlContext.Transforms.LoadRawImageBytes(
        outputColumnName: "Image",
        imageFolder: "",
        inputColumnName: "ImagePath"))
    ;

var trainingPipeline = mlContext.MulticlassClassification.Trainers.ImageClassification(
        featureColumnName: "Image",
        labelColumnName: "LabelAsKey");

var postProcessingPipeline = mlContext.Transforms.Conversion.MapKeyToValue(
        outputColumnName: "PredictedLabelValue",
        inputColumnName: "PredictedLabel");

var pipeline = preprocessingPipeline
    .Append(trainingPipeline)
    .Append(postProcessingPipeline);

ITransformer trainedModel = pipeline.Fit(imageData);
mlContext.Model.Save(trainedModel, imageData.Schema, "model.zip");
```

## Prediction code

```csharp
var loadedModel = mlContext.Model.Load("model.zip", out var modelInputSchema);

var predictionEngine = mlContext.Model.CreatePredictionEngine<ImageData, ModelOutput>(loadedModel);
var result = predictionEngine.Predict(new ImageData() { ImagePath = "training_images/roses/10503217854_e66a804309.jpg" });

Console.WriteLine($"Image: {result.ImagePath}");
Console.WriteLine($"Predicted: {result.PredictedLabel}");
Console.WriteLine($"Probability: {result.Score.Max():P2}");
```

## Data

From [TensorFlow examples](http://download.tensorflow.org/example_images/flower_photos.tgz).
