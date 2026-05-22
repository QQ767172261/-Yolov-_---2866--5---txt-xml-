![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/059d5ac129684691bf1647a92b9670bf.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7165dd5c381f406bbb5232677137e4c6.png)
基于YOLOv8的训练代码。这个数据集包含2866张图像，标注了5类检测目标：Person、Car、Bicycle、OtherVehicle、DontCare。标注格式为YOLO格式，可以直接用于YOLO系列目标检测算法模型训练。

好的，让我们来详细介绍无人机高空红外数据集，并提供基于YOLOv8的训练代码。这个数据集包含2866张图像，标注了5类检测目标：Person、Car、Bicycle、OtherVehicle、DontCare。标注格式为YOLO格式，可以直接用于YOLO系列目标检测算法模型训练。

### 1. 数据集介绍

#### 数据集目录结构

假设你的数据集已经准备好，并且分为训练集、验证集和测试集。数据集目录结构如下：

```
drone_ir_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

#### 数据集标注格式

YOLO格式的标注文件是TXT文件，每行表示一个目标，格式如下：

```
class_id center_x center_y width height
```

其中：
- `class_id` 是类别的索引（从0开始）。
- `center_x` 和 `center_y` 是目标框中心点的归一化坐标。
- `width` 和 `height` 是目标框宽度和高度的归一化值。

### 2. 数据集配置文件 (`data.yaml`)

创建一个`data.yaml`文件，配置数据集的路径和类别信息：

```yaml
path: ./drone_ir_dataset  # 数据集路径
train: images/train  # 训练集图像路径
val: images/val  # 验证集图像路径
test: images/test  # 测试集图像路径

nc: 5  # 类别数
names: ['Person', 'Car', 'Bicycle', 'OtherVehicle', 'DontCare']  # 类别名称
```

### 3. 训练脚本 (`train.py`)

```python
from ultralytics import YOLO

def train_model(data_yaml_path, model_config, epochs, batch_size, img_size, augment):
    # 加载模型
    model = YOLO(model_config)

    # 训练模型
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        augment=augment
    )

    # 保存模型
    model.save("runs/train/drone_ir/best.pt")

if __name__ == "__main__":
    data_yaml_path = 'drone_ir_dataset/data.yaml'
    model_config = 'yolov8n.yaml'  # 你可以选择不同的YOLOv8模型配置，如yolov8s.yaml, yolov8m.yaml等
    epochs = 100
    batch_size = 16
    img_size = 640
    augment = True

    train_model(data_yaml_path, model_config, epochs, batch_size, img_size, augment)
```

### 4. 预测脚本 (`predict.py`)

```python
import cv2
import torch
from ultralytics import YOLO

def predict_image(image_path, model_path, img_size=640):
    # 加载模型
    model = YOLO(model_path)

    # 读取图像
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 进行预测
    results = model(image_rgb, size=img_size)

    # 处理预测结果
    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        labels = result.boxes.cls.cpu().numpy().astype(int)

        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = map(int, box)
            class_name = ['Person', 'Car', 'Bicycle', 'OtherVehicle', 'DontCare'][label]
            color = (0, 255, 0) if label == 0 else (0, 0, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, f'{class_name} {score:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # 显示图像
    cv2.imshow('Prediction', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    image_path = 'path_to_your_image.jpg'
    model_path = 'runs/train/drone_ir/best.pt'
    predict_image(image_path, model_path)
```

### 5. 运行脚本

1. **训练模型**：
   ```bash
   python train.py
   ```

2. **进行预测**：
   ```bash
   python predict.py
   ```

### 6. 详细解释

#### 数据集配置文件 (`data.yaml`)

- `path`: 数据集的根目录路径。
- `train`: 训练集图像的路径。
- `val`: 验证集图像的路径。
- `test`: 测试集图像的路径。
- `nc`: 类别数。
- `names`: 类别名称列表。

#### 训练脚本 (`train.py`)

1. **导入依赖项**：
   - `from ultralytics import YOLO`：导入YOLOv8模型。

2. **定义训练函数**：
   - `train_model`：加载模型，设置训练参数，训练模型，并保存最佳模型。

3. **主函数**：
   - 设置数据集路径、模型配置、训练参数等。
   - 调用`train_model`函数进行训练。

#### 预测脚本 (`predict.py`)

1. **导入依赖项**：
   - `import cv2`：导入OpenCV库。
   - `import torch`：导入PyTorch库。
   - `from ultralytics import YOLO`：导入YOLOv8模型。

2. **定义预测函数**：
   - `predict_image`：加载模型，读取图像，进行预测，处理预测结果，并显示带有标注的图像。

3. **主函数**：
   - 设置图像路径和模型路径。
   - 调用`predict_image`函数进行预测。

### 7. 注意事项

1. **数据集路径**：确保数据集路径正确，特别是`data.yaml`文件中的路径。
2. **模型配置**：可以选择不同的YOLOv8模型配置，如`yolov8s.yaml`, `yolov8m.yaml`等，根据你的计算资源和需求选择合适的模型。
3. **图像大小**：`img_size`可以根据实际需求调整，通常使用640或1280。
4. **数据增强**：`augment`参数控制是否启用数据增强，可以在训练过程中提高模型的泛化能力。

### 总结

通过以上步骤，你可以构建一个基于YOLOv8模型的无人机高空红外数据集目标检测系统。`train.py`用于训练模型，`predict.py`用于加载训练好的模型并进行预测。希望这些信息对你有帮助！如果你有任何其他问题或需要进一步的帮助，请随时告诉我。
