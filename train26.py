
# from ultralytics import YOLO

# if __name__ == '__main__':  # 这一行是关键！
#     model = YOLO("yolo11n.pt")
#     results = model.train(data="ultralytics/cfg/datasets/VisDrone.yaml",
#                           epochs=100,
#                           batch=8,  # 批量大小，即单次输入多少图片训练
#                           imgsz=640,
#                           )
    
# from ultralytics import YOLO

# if __name__ == '__main__':
#     # 加载第n轮断的checkpoint继续训练
#     model = YOLO("runs/detect/train-2/weights/last.pt")
    
#     results = model.train(
#         resume=True,  # 关键：从上次中断的地方继续
#         epochs=100,   # 总训练轮数不变
#         imgsz=640,
#         batch=4,      # 临时减小batch size，避免再次内存溢出
#         workers=2,    # Windows上不要超过2
#         device=0,
#         project="VisDrone",
#         name="yolo11n_640_continue",
#         exist_ok=True
#     )