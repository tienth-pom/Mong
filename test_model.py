import os
from ultralytics import YOLO
from PIL import Image
from tkinter import Tk, filedialog

# ======================= CONFIG ============================
MODEL_PATH = r"runs_train/trash_classifier_retrain3/weights/best.pt"
# ===========================================================

print("📦 Đang tải model...")
model = YOLO(MODEL_PATH)
print("✅ Tải model thành công!\n")

# ======================= CHỌN ẢNH TRỰC TIẾP ====================
print("📂 Hãy chọn các ảnh cần phân loại...")

Tk().withdraw()  # Ẩn cửa sổ Tkinter
image_extensions = [
    ("Image files", "*.jpg;*.jpeg;*.png;*.bmp"),
    ("All files", "*.*")
]

image_files = filedialog.askopenfilenames(
    title="Chọn một hoặc nhiều ảnh để phân loại",
    filetypes=image_extensions
)

if not image_files:
    print("❌ Không có ảnh nào được chọn!")
    exit()

print(f"🔍 Tìm thấy {len(image_files)} ảnh. Bắt đầu nhận diện...\n")

# ======================= DỰ ĐOÁN ============================
for image_path in image_files:
    try:
        img = Image.open(image_path)

        results = model.predict(source=img)
        probs = results[0].probs

        best_id = probs.top1
        best_conf = probs.top1conf
        class_name = model.names[best_id]

        print("===============================================")
        print(f"📄 Ảnh: {os.path.basename(image_path)}")
        print(f"➡ Kết quả: {class_name}")
        print(f"➡ Độ tin cậy: {best_conf * 100:.2f}%")

        # Top-3 kết quả
        print("\nTop-3 dự đoán:")
        for idx in probs.top5[:3]:
            print(f" - {model.names[idx]}: {probs.data[idx] * 100:.2f}%")

    except Exception as e:
        print(f"⚠ Lỗi khi xử lý ảnh: {image_path}")
        print(f"Chi tiết lỗi: {e}")

print("\n🎉 Hoàn thành nhận diện tất cả ảnh!")
