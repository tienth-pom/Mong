import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageOps
from ultralytics import YOLO
import cv2
import threading
import os

# ============================================================
# CONFIG
# ============================================================
MODEL_PATH = r"C:/Users/MONG/Documents/DoAn/runs_train/trash_classifier_retrain3/weights/best.pt"
CAM_ID = 0
IMG_SIZE = 224

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Không tìm thấy model tại: {MODEL_PATH}")

print(">> Loading YOLOv8...")
model = YOLO(MODEL_PATH)

# ============================================================
# THÔNG TIN HỌC TẬP THEO TỪNG LOẠI RÁC
# ============================================================
"""
Lưu ý:
- Các key trong TRASH_INFO phải giống tên class trong model.names
  Ví dụ: nếu model.names = {0: 'organic', 1: 'plastic', ...}
  thì TRASH_INFO nên dùng 'organic', 'plastic', ...
"""

TRASH_INFO = {
    "cardboard": {
        "ten": "Rác bìa cứng",
        "mo_ta": "Bao gồm thùng carton, hộp giấy cứng, bìa đóng gói sản phẩm.",
        "goi_y": "Bé nên xếp gọn hoặc làm phẳng rồi cho vào thùng rác tái chế (màu xanh dương)."
    },
    "glass": {
        "ten": "Rác thủy tinh",
        "mo_ta": "Gồm chai thủy tinh, lọ thủy tinh, hũ thủy tinh sạch.",
        "goi_y": "Bé nên cẩn thận để tránh vỡ và cho vào thùng tái chế dành cho thủy tinh."
    },
    "metal": {
        "ten": "Rác kim loại",
        "mo_ta": "Ví dụ như lon nhôm, hộp sắt, nắp kim loại và các vật dụng kim loại sạch.",
        "goi_y": "Bé hãy làm sạch và cho vào thùng tái chế kim loại (màu vàng hoặc theo quy định địa phương)."
    },
    "paper": {
        "ten": "Rác giấy",
        "mo_ta": "Bao gồm giấy in, báo, tạp chí, túi giấy, thùng giấy.",
        "goi_y": "Bé hãy giữ giấy khô, không dính dầu mỡ rồi cho vào thùng tái chế giấy."
    },
    "plastic": {
        "ten": "Rác nhựa tái chế",
        "mo_ta": "Bao gồm chai nhựa, ly nhựa sạch, bao bì nhựa có thể tái chế.",
        "goi_y": "Bé nên rửa sạch và cho vào thùng rác tái chế (thường màu xanh dương)."
    },
    "trash": {
        "ten": "Rác thải sinh hoạt",
        "mo_ta": "Bao gồm thức ăn thừa, túi nilon bẩn, vật phẩm không thể tái chế.",
        "goi_y": "Bé hãy buộc kín và bỏ vào thùng rác sinh hoạt (màu xám hoặc xanh lá)."
    }
}


def get_trash_info(cls_name: str):
    """Lấy thông tin học tập từ class name."""
    info = TRASH_INFO.get(cls_name)
    if info is None:
        # Nếu không có trong dict, trả về dạng mặc định
        return {
            "ten": f"Loại rác: {cls_name}",
            "mo_ta": "Chưa có mô tả chi tiết cho loại rác này.",
            "goi_y": "Bé hãy hỏi giáo viên hoặc người lớn để biết cách phân loại đúng nhé."
        }
    return info


# ============================================================
# TẠO APP TKINTER
# ============================================================

app = tk.Tk()
app.title("Phần mềm học tập phân loại rác")
app.geometry("1100x720")
app.configure(bg="#E9F7EF")

# ----------------- BIẾN TRẠNG THÁI -----------------
camera_running = False
cap = None

current_class_var = tk.StringVar(value="Chưa có dữ liệu")
current_conf_var = tk.StringVar(value="---")
info_title_var = tk.StringVar(value="Thông tin loại rác")
info_desc_var = tk.StringVar(value="Bé hãy chọn ảnh hoặc bật camera để bắt đầu học phân loại rác nhé!")
info_tip_var = tk.StringVar(value="")


# ============================================================
# HÀM CẬP NHẬT THÔNG TIN HỌC TẬP
# ============================================================
def update_learning_panel(cls_name: str, conf: float):
    """Cập nhật panel bên phải (thông tin học tập)."""
    info = get_trash_info(cls_name)
    current_class_var.set(info["ten"])
    current_conf_var.set(f"Độ tin cậy: {conf:.1f}%")
    info_title_var.set(f"Bé đang học về: {info['ten']}")
    info_desc_var.set(info["mo_ta"])
    info_tip_var.set(f"Gợi ý: {info['goi_y']}")


# ============================================================
# LAYOUT GIAO DIỆN
# ============================================================

# --------- TIÊU ĐỀ ---------
title_frame = tk.Frame(app, bg="#E9F7EF")
title_frame.pack(fill="x", pady=(10, 5))

title_label = tk.Label(
    title_frame,
    text="PHẦN MỀM HỌC TẬP PHÂN LOẠI RÁC THẢI",
    font=("Segoe UI", 22, "bold"),
    bg="#E9F7EF",
    fg="#1F618D"
)
title_label.pack()

subtitle_label = tk.Label(
    title_frame,
    text="Giúp học sinh tiểu học nhận diện và phân loại rác qua hình ảnh",
    font=("Segoe UI", 12),
    bg="#E9F7EF",
    fg="#2E4053"
)
subtitle_label.pack()

# --------- KHUNG NỘI DUNG CHÍNH (TRÁI + PHẢI) ---------
main_frame = tk.Frame(app, bg="#E9F7EF")
main_frame.pack(fill="both", expand=True, padx=15, pady=10)

# --- BÊN TRÁI: HÌNH ẢNH + KẾT QUẢ YOLO ---
left_frame = tk.Frame(main_frame, bg="#FFFFFF", bd=2, relief="groove")
left_frame.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=5)

left_title = tk.Label(
    left_frame,
    text="Khu vực nhận diện hình ảnh",
    font=("Segoe UI", 14, "bold"),
    bg="#FFFFFF",
    fg="#117864"
)
left_title.pack(pady=8)

display_frame = tk.Frame(left_frame, bg="#D5F5E3", bd=2, relief="ridge")
display_frame.pack(pady=10, padx=10, fill="both", expand=True)

display_label = tk.Label(display_frame, bg="#D5F5E3")
display_label.pack(expand=True)

result_label = tk.Label(
    left_frame,
    text="Kết quả: ---",
    font=("Segoe UI", 14, "bold"),
    bg="#FFFFFF",
    fg="#444444"
)
result_label.pack(pady=10)

# --- BÊN PHẢI: PHÀN HỌC TẬP ---
right_frame = tk.Frame(main_frame, bg="#FFFFFF", bd=2, relief="groove", width=350)
right_frame.pack(side="right", fill="y", pady=5)

learning_title = tk.Label(
    right_frame,
    text="Góc học tập về rác thải",
    font=("Segoe UI", 14, "bold"),
    bg="#FFFFFF",
    fg="#884EA0"
)
learning_title.pack(pady=8)

# Nhãn loại rác hiện tại
current_class_label = tk.Label(
    right_frame,
    textvariable=current_class_var,
    font=("Segoe UI", 13, "bold"),
    bg="#FFFFFF",
    fg="#21618C",
    wraplength=300,
    justify="left"
)
current_class_label.pack(pady=(5, 2), anchor="w", padx=10)

current_conf_label = tk.Label(
    right_frame,
    textvariable=current_conf_var,
    font=("Segoe UI", 11),
    bg="#FFFFFF",
    fg="#616A6B",
    wraplength=300,
    justify="left"
)
current_conf_label.pack(pady=(0, 5), anchor="w", padx=10)

# Khung mô tả
info_frame = tk.Frame(
    right_frame,
    bg="#FFFFFF",
    bd=1,
    relief="solid"
)
info_frame.pack(fill="both", expand=True, padx=10, pady=10)

info_title_label = tk.Label(
    info_frame,
    textvariable=info_title_var,
    font=("Segoe UI", 12, "bold"),
    bg="#FFFFFF",
    fg="#7D3C98",
    anchor="w",
    justify="left"
)
info_title_label.pack(fill="x", padx=8, pady=(8, 4))

info_desc_label = tk.Label(
    info_frame,
    textvariable=info_desc_var,
    font=("Segoe UI", 11),
    bg="#FFFFFF",
    fg="#424949",
    wraplength=300,
    justify="left"
)
info_desc_label.pack(pady=6, padx=8, anchor="w")

info_tip_label = tk.Label(
    info_frame,
    textvariable=info_tip_var,
    font=("Segoe UI", 11, "italic"),
    bg="#FFFFFF",
    fg="#145A32",
    wraplength=300,
    justify="left"
)
info_tip_label.pack(pady=(4, 10), padx=8, anchor="w")

# --------- KHUNG NÚT CHỨC NĂNG ---------
button_frame = tk.Frame(app, bg="#E9F7EF")
button_frame.pack(pady=10)

btn_choose = tk.Button(
    button_frame,
    text="📁 Chọn ảnh từ máy",
    command=lambda: choose_image(),
    font=("Segoe UI", 11, "bold"),
    bg="#27AE60",
    fg="white",
    padx=18,
    pady=6
)
btn_choose.grid(row=0, column=0, padx=8)

btn_camera = tk.Button(
    button_frame,
    text="🎥 Bật Camera học trực tiếp",
    command=lambda: run_camera(),
    font=("Segoe UI", 11, "bold"),
    bg="#2980B9",
    fg="white",
    padx=18,
    pady=6
)
btn_camera.grid(row=0, column=1, padx=8)

btn_stop = tk.Button(
    button_frame,
    text="🛑 Tắt Camera",
    command=lambda: stop_camera(),
    font=("Segoe UI", 11, "bold"),
    bg="#C0392B",
    fg="white",
    padx=18,
    pady=6
)
btn_stop.grid(row=0, column=2, padx=8)

# --------- FOOTER ---------
footer_label = tk.Label(
    app,
    text="Hãy cùng bé học phân loại rác để bảo vệ môi trường xanh sạch đẹp hơn 🌱",
    font=("Segoe UI", 10, "italic"),
    bg="#E9F7EF",
    fg="#566573"
)
footer_label.pack(pady=(0, 10))


# ============================================================
# HÀM CHỌN ẢNH
# ============================================================
def choose_image():
    global camera_running, cap
    # Tắt camera nếu đang chạy
    camera_running = False
    if cap is not None:
        cap.release()

    path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg *.png *.jpeg *.bmp *.webp")]
    )
    if not path:
        return

    # Load ảnh
    try:
        img = Image.open(path)
    except Exception as e:
        messagebox.showerror("Lỗi", f"Không thể mở ảnh:\n{e}")
        return

    img = ImageOps.contain(img, (600, 400))
    tk_img = ImageTk.PhotoImage(img)

    display_label.configure(image=tk_img)
    display_label.image = tk_img

    # Dự đoán
    results = model(path)[0]
    cls_id = int(results.probs.top1)
    cls_name = model.names[cls_id]
    conf = float(results.probs.top1conf) * 100

    label = f"{cls_name} ({conf:.2f}%)"
    result_label.configure(text=f"Kết quả: {label}", fg="#0066CC")

    # Cập nhật góc học tập
    update_learning_panel(cls_name, conf)


# ============================================================
# HÀM CHẠY CAMERA REAL-TIME (CÓ KHUNG NHẬN DIỆN)
# ============================================================
def run_camera():
    global camera_running, cap

    # Nếu camera đã chạy thì không bật lại nữa
    if camera_running:
        return

    camera_running = True
    cap = cv2.VideoCapture(CAM_ID)

    if not cap.isOpened():
        result_label.configure(text="❌ Không mở được camera!", fg="red")
        camera_running = False
        return

    def camera_loop():
        global camera_running, cap

        while camera_running:
            ret, frame = cap.read()
            if not ret:
                break

            # Lấy kích thước khung hình
            h, w, _ = frame.shape

            # Tính toạ độ khung nhận diện (ở giữa khung hình)
            box_w = int(w * 0.5)   # rộng ~50% khung hình
            box_h = int(h * 0.5)   # cao  ~50% khung hình
            x1 = w // 2 - box_w // 2
            y1 = h // 2 - box_h // 2
            x2 = x1 + box_w
            y2 = y1 + box_h

            # Cắt vùng bên trong khung để đưa vào mô hình
            roi = frame[y1:y2, x1:x2]

            # Resize ROI cho phù hợp kích thước input của model
            roi_resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))

            # Dự đoán trên ROI
            results = model.predict(roi_resized, verbose=False)
            probs = results[0].probs
            cls_id = int(probs.top1)
            conf = float(probs.top1conf) * 100
            cls_name = model.names[cls_id]
            label = f"{cls_name} ({conf:.1f}%)"

            # Vẽ khung nhận diện ở giữa màn hình
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),  # màu xanh lá
                2
            )

            # Gợi ý cho người dùng đưa rác vào khung
            cv2.putText(
                frame,
                "Dua rac vao khung",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Hiển thị nhãn kết quả ở góc trên trái
            cv2.putText(
                frame,
                label,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                3
            )

            # Chuyển frame sang Tkinter
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            img = ImageOps.contain(img, (700, 450))
            tk_img = ImageTk.PhotoImage(img)

            # Cập nhật ảnh và kết quả
            display_label.configure(image=tk_img)
            display_label.image = tk_img
            result_label.configure(text=f"Kết quả: {label}", fg="#009933")

            # Cập nhật góc học tập
            update_learning_panel(cls_name, conf)

        if cap is not None:
            cap.release()

    threading.Thread(target=camera_loop, daemon=True).start()


# ============================================================
# HÀM TẮT CAMERA
# ============================================================
def stop_camera():
    global camera_running, cap
    camera_running = False
    result_label.configure(text="Camera đã tắt", fg="gray")
    if cap is not None:
        cap.release()


# ============================================================
# CHẠY APP
# ============================================================
if __name__ == "__main__":
    app.mainloop()
