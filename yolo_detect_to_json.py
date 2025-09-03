
from ultralytics import YOLO
import cv2
import json
import os

# 加载模型（可替换为你训练的模型路径）
model = YOLO("yolov8n.pt")

# 类别映射表（按实际数据集编号对应）
label_map = {
    0: "People",
    1: "bike",
    2: "Light",
    3: "Roadblock"
}

# 输入图像文件夹路径
image_dir = "images_to_detect"
output_list = []

# 遍历检测每张图
for img_name in os.listdir(image_dir):
    if not img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
        continue

    img_path = os.path.join(image_dir, img_name)
    results = model(img_path)

    objects = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = label_map.get(cls_id)
            if not label:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            objects.append({
                "label": label,
                "bbox": [x1, y1, x2, y2]
            })

    output_list.append({
        "image_name": img_name,
        "objects": objects
    })

# 保存结果为 JSON 文件
with open("李佳明_predicted_result.json", "w", encoding="utf-8") as f:
    json.dump(output_list, f, indent=2, ensure_ascii=False)

print("检测完成，结果已保存为 JSON 文件。")
