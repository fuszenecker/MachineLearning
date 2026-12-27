# 🧠 Machine learning with .NET

**Four small, complete examples and the notes behind them.** No Python service, no cloud: everything runs
in a C# console application with [ML.NET](https://learn.microsoft.com/dotnet/machine-learning/).

| Project | Question | Technique | Model |
| --- | --- | --- | --- |
| [Diabetes](Diabetes) | Is this patient likely to have diabetes? | Binary classification, logistic regression | Trained here, in seconds |
| [ImageClassificationTensorflow](ImageClassificationTensorflow) | Which flower is in the photo? | Transfer learning with TensorFlow | Trained here, in about 23 minutes |
| [ObjectDetectionOnnx](ObjectDetectionOnnx) | What is in the photo? | Ready-made ResNet-152, 1,000 classes | [Separate download](ObjectDetectionOnnx/README.md) |
| [AgeDetectionOnnx](AgeDetectionOnnx) | How old is the person in the photo? | Ready-made GoogLeNet, 8 age groups | Included |

## Quick start

You need a .NET SDK. The projects target .NET 10.

```bash
git clone git@github.com:fuszenecker/MachineLearning.git    # about 500 MB, because of the images
cd MachineLearning/Diabetes
dotnet run
```

```text
Accuracy: 0.7714285714285715
Prediction 1: False
Prediction 2: True
```

Start here: it is the shortest route from a CSV file to a saved model and a prediction.

## The examples

### 🩺 Diabetes

768 records with eight measurements each (pregnancies, glucose, blood pressure, BMI, age and so on). 80%
is used for training and 20% for testing.

Is 77% good? Of the 768 people, 500 tested negative, so always answering “no” would already be right 65%
of the time. That comparison matters more than the accuracy alone. *An exercise, not a medical tool.*

### 🌻 Flowers

3,670 photos in five classes. The folder name is the label, so you can train on your own photos by
replacing the folders.

| Class | Photos |
| --- | ---: |
| dandelion | 898 photos |
| tulips | 799 photos |
| sunflowers | 699 photos |
| roses | 641 photos |
| daisy | 633 photos |

```bash
cd ImageClassificationTensorflow
dotnet run -- path/to/photo.jpg
```

The program trains the model every time it starts. A measured run took 23 minutes and recognised the
sample rose with 99.60% probability. That photo is also in the training set, so test with your own.

⚠️ The version of TensorFlow has to fit ML.NET: `SciSharp.TensorFlow.Redist` **2.11.4** for ML.NET 5 and 6,
2.3.1 for ML.NET 2 and 3.

The first run downloads a pre-trained network (about 100 MB). ML.NET gives up on a slow connection
(“Error downloading resource”); then download
[the file](https://aka.ms/mlnet-resources/meta/resnet_v2_50_299.meta) yourself into `/tmp/MLNET/`, with the same name.

### 🐱 Objects

```bash
cd ObjectDetectionOnnx
dotnet run -- Images/cat.jpg
```

Prints the ten most likely classes. Despite its name, the example classifies the whole image and does not
locate objects in it. [Download the model](ObjectDetectionOnnx/README.md) first.

### 🎂 Age

```bash
cd AgeDetectionOnnx
dotnet run
```

Prints a probability for each age group from 0–2 to 60+. To try another photo, put it in `Images/` and
change the file name in [`Program.cs`](AgeDetectionOnnx/Program.cs).

## Notes

| Note | Contents |
| --- | --- |
| [Multiclass classification](Multiclass%20classification.md) | Categorical features, one-hot encoding, saving and loading a model |
| [TensorFlow training](TensorFlow%20training.md) | Image classification, package versions, GPU |
| [Onnx](Onnx.md) | Inspecting and using ONNX models |

## ML.NET in one picture

```mermaid
flowchart LR
    D[(Data)] --> F
    E[Estimator<br/>untrained] -->|Fit| F[Transformer<br/>trained model]
    F -->|Transform| B[Results for<br/>a whole data set]
    F -->|Predict| O[Result for<br/>one item]
```

| Term | Meaning |
| --- | --- |
| `Estimator` | Untrained model |
| `Transformer` | Trained model |
| `Fit` | Train the model |
| `Transform` | Use the trained pipeline on a data collection, for example the test set |
| `Predict` | Use the trained model on a single input item |

## Further reading

- ML.NET: [learning center](https://learn.microsoft.com/en-us/dotnet/machine-learning/),
  [step-by-step tutorials](https://learn.microsoft.com/en-us/dotnet/machine-learning/tutorials/),
  [tasks in detail](https://learn.microsoft.com/en-us/dotnet/machine-learning/resources/tasks)
- [Code samples](https://github.com/dotnet/machinelearning-samples/tree/main/samples/csharp/getting-started)
- Data processing with [DataFrame](https://learn.microsoft.com/en-us/dotnet/api/microsoft.data.analysis.dataframe?view=ml-dotnet-preview)

## License

[MIT](LICENSE) for the code. The [flower photos](http://download.tensorflow.org/example_images/flower_photos.tgz)
and the pre-trained models have their own licenses.
