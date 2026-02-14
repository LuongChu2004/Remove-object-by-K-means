import cv2
import numpy as np
import matplotlib.pyplot as plt

# =========================
# 1. Đọc ảnh màu và resize
# =========================
img = cv2.imread("meme.jpg")  # đổi thành tên ảnh của bạn
img = cv2.resize(img, (256, 256))
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# =========================
# 2. Sobel 3x3 (OpenCV)
# =========================
sobelx_3 = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
sobely_3 = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
sobel_3 = np.sqrt(sobelx_3**2 + sobely_3**2)

# =========================
# 3. Sobel 5x5 (theo mặt nạ đề bài)
# =========================
Hx = np.array([
    [-5, -4,  0,  4,  5],
    [-8, -10, 0, 10,  8],
    [-10,-20, 0, 20, 10],
    [-8, -10, 0, 10,  8],
    [-5, -4,  0,  4,  5]
], dtype=np.float32)

Hy = np.array([
    [-5, -8, -10, -8, -5],
    [-4, -10,-20, -10,-4],
    [ 0,   0,   0,   0,  0],
    [ 4,  10,  20,  10,  4],
    [ 5,   8,  10,   8,  5]
], dtype=np.float32)

sobelx_5 = cv2.filter2D(img_gray, -1, Hx)
sobely_5 = cv2.filter2D(img_gray, -1, Hy)
sobel_5 = np.sqrt(sobelx_5.astype(float)**2 + sobely_5.astype(float)**2)

# =========================
# 4. Laplace 3x3 (OpenCV)
# =========================
laplace_3 = cv2.Laplacian(img_gray, cv2.CV_64F, ksize=3)

# =========================
# 5. Laplace 5x5 (theo mặt nạ đề bài)
# =========================
L = np.array([
    [0,  0, -1,  0,  0],
    [0, -1, -2, -1,  0],
    [-1,-2, 16, -2, -1],
    [0, -1, -2, -1,  0],
    [0,  0, -1,  0,  0]
], dtype=np.float32)

laplace_5 = cv2.filter2D(img_gray, -1, L)

# =========================
# 6. Hiển thị kết quả
# =========================
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.title("Ảnh gốc")
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(2, 3, 2)
plt.title("Sobel 3x3")
plt.imshow(sobel_3, cmap='gray')
plt.axis("off")

plt.subplot(2, 3, 3)
plt.title("Sobel 5x5")
plt.imshow(sobel_5, cmap='gray')
plt.axis("off")

plt.subplot(2, 3, 5)
plt.title("Laplace 3x3")
plt.imshow(np.abs(laplace_3), cmap='gray')
plt.axis("off")

plt.subplot(2, 3, 6)
plt.title("Laplace 5x5")
plt.imshow(np.abs(laplace_5), cmap='gray')
plt.axis("off")

plt.tight_layout()
plt.show()
