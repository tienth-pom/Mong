from ultralytics import YOLO
import os
import sys

# ============================================================
# CONFIG
# ============================================================
DATASET_DIR = "dataset_yolov8"         # thư mục dataset chứa train/ và val/
MODEL_NAME = "yolov8n-cls.pt"          # model YOLOv8 cho classification
EPOCHS = 50
IMG_SIZE = 224
BATCH = 32

# ============================================================
# KIỂM TRA DATASET TRƯỚC KHI TRAIN
# ============================================================
print("\n=== KIỂM TRA DATASET ===")

required_folders = [
    os.path.join(DATASET_DIR, "train"),
    os.path.join(DATASET_DIR, "val")
]

for folder in required_folders:
    if not os.path.exists(folder):
        print(f"❌ Lỗi: Không tìm thấy thư mục: {folder}")
        sys.exit(1)

    # check xem có ảnh không
    has_image = False
    for root, dirs, files in os.walk(folder):
        for f in files:
            if f.lower().endswith((".jpg", ".png", ".jpeg")):
                has_image = True
                break

    if not has_image:
        print(f"❌ Lỗi: Không tìm thấy ảnh trong: {folder}")
        sys.exit(1)

print("✅ Dataset hợp lệ! Bắt đầu đào tạo...\n")

os.makedirs("runs_train", exist_ok=True)

# ============================================================
# TRAINING
# ============================================================

print(">> Đang tải model YOLOv8...")
model = YOLO(MODEL_NAME)

print("\n==============================================")
print("        BẮT ĐẦU TRAINING MÔ HÌNH")
print("==============================================\n")

results = model.train(
    data=DATASET_DIR,     # CHO CLASSIFICATION PHẢI LÀ THƯ MỤC dataset
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH,
    project="runs_train",
    name="trash_classifier_retrain",   # tạo RUN mới -> học lại từ đầu
    verbose=True,
)

print("\n==============================================")
print("              TRAINING DONE!")
print("==============================================")
print("\nSaved outputs:")
print(" - best model: runs_train/trash_classifier_retrain/weights/best.pt")
print(" - last model: runs_train/trash_classifier_retrain/weights/last.pt")
