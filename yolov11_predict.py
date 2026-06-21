

from ultralytics import YOLO
# 加载预训练的 YOLOv8n 模型
# model = YOLO('runs/detect/train8/weights/best.pt')
model = YOLO(r'best.pt')
# 定义图像文件的路径
source = r'6.jpg' #更改为自己的图片路径
# 运行推理，并附加参数
model.predict(source, save=True)


# from ultralytics import YOLO
# # 加载训练好的模型，改为自己的路径
# model = YOLO('runs/detect/train/weights/best.pt')
# # 修改为自己的图像或者文件夹的路径
# source = 'test1.jpg' #修改为自己的图片路径及文件名
# # 运行推理，并附加参数
# model.predict(source, save=True)
