# 🚀 LeNet5 Smile Detection - Hướng dẫn chạy từ đầu

Ứng dụng nhận diện nụ cười real-time sử dụng LeNet5 CNN và OpenCV.

## 🎯 Yêu cầu hệ thống

- **Python:** 3.8+ (khuyến nghị 3.9-3.12)
- **Webcam:** Camera tích hợp hoặc USB camera
- **OS:** Windows, macOS, Linux
- **RAM:** Tối thiểu 4GB

## 📋 Bước 1: Clone Repository

```bash
# Clone project từ GitHub
git clone https://github.com/bardockAN/LeNet_SmileDetection.git

# Chuyển vào thư mục project
cd LeNet_SmileDetection
```

## 🐍 Bước 2: Tạo Python Virtual Environment

### Trên Windows:
```bash
# Tạo virtual environment
python -m venv .venv

# Kích hoạt virtual environment
.venv\Scripts\activate

# Kiểm tra đã kích hoạt thành công
python --version
```

### Trên macOS/Linux:
```bash
# Tạo virtual environment
python3 -m venv .venv

# Kích hoạt virtual environment
source .venv/bin/activate

# Kiểm tra đã kích hoạt thành công
python --version
```

## 📦 Bước 3: Cài đặt Dependencies

```bash
# Cài đặt tất cả package cần thiết
pip install -r requirements.txt

# Kiểm tra TensorFlow đã cài thành công
python -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__)"
```

## 🎯 Bước 4: Kiểm tra các file cần thiết

Đảm bảo các file sau có trong project:

```
LeNet_SmileDetect/
├── detect_smile.py                    # Script chính
├── haarcascade_frontalface_default.xml # Face detection model
├── requirements.txt                   # Dependencies
├── output/
│   └── lenet_model.h5                # Trained LeNet5 model
└── README.md
```

## 🚀 Bước 5: Chạy ứng dụng

### Cách 1: Chạy trực tiếp (Khuyến nghị)
```bash
python detect_smile.py -c haarcascade_frontalface_default.xml -m output/lenet_model.h5
```

### Cách 2: Sử dụng đường dẫn đầy đủ (Windows)
```bash
.venv\Scripts\python.exe detect_smile.py -c haarcascade_frontalface_default.xml -m output\lenet_model.h5
```

## 🎮 Cách sử dụng

1. **Chạy lệnh** → Cửa sổ "Face" sẽ mở
2. **Cười** → Khung vuông chuyển sang **màu XANH** 😊
3. **Không cười** → Khung vuông màu **ĐỎ** 😐
4. **Nhấn 'q'** → Thoát ứng dụng

## 🔧 Giải thích tham số

- `python detect_smile.py`: Chạy script chính
- `-c haarcascade_frontalface_default.xml`: File cascade cho face detection
- `-m output/lenet_model.h5`: Model LeNet5 đã được train

## ❗ Troubleshooting

### Lỗi: "No module named 'tensorflow'"
```bash
# Kích hoạt virtual environment và cài lại
pip install tensorflow==2.16.1
```

### Lỗi: "Camera not found"
```bash
# Kiểm tra camera
python -c "import cv2; cap = cv2.VideoCapture(0); print('Camera OK' if cap.isOpened() else 'Camera Error'); cap.release()"
```

### Lỗi: "File not found"
```bash
# Kiểm tra các file cần thiết
ls -la haarcascade_frontalface_default.xml
ls -la output/lenet_model.h5
```

### Virtual Environment không kích hoạt
```bash
# Windows
.venv\Scripts\activate

# macOS/Linux  
source .venv/bin/activate
```

## 📊 Thông số kỹ thuật

- **Model:** LeNet5 CNN
- **Accuracy:** ~88% on validation set
- **FPS:** 30-37 frames per second
- **Input:** 32x32 grayscale images
- **Output:** Binary classification (Smiling/Not Smiling)

## 🛠️ Development Setup

Nếu muốn train lại model:

```bash
# Chạy notebook training
jupyter notebook train_model.ipynb
```

## 📞 Hỗ trợ

Nếu gặp vấn đề:

1. **Kiểm tra Python version:** `python --version`
2. **Kiểm tra virtual env:** `which python` (macOS/Linux) hoặc `where python` (Windows)
3. **Kiểm tra dependencies:** `pip list`
4. **Tạo issue** trên GitHub repository

## 🎉 Demo

Khi chạy thành công, bạn sẽ thấy:
- Real-time video từ webcam
- Khung vuông màu xanh khi cười
- Khung vuông màu đỏ khi không cười  
- Phần trăm confidence của model
- Trạng thái buffer (X/5)

**Nhấn 'q' để thoát!**