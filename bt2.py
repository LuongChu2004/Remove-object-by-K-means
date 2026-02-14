import cv2
import numpy as np
import matplotlib.pyplot as plt

# ===============================
# ĐỌC ẢNH XÁM
# ===============================
img = cv2.imread("Screenshot-2026-01-13-184503.jpg", cv2.IMREAD_GRAYSCALE)
if img is None:
    print("Không đọc được ảnh")
    exit()

h, w = img.shape

# ===============================
# THÊM NHIỄU MUỐI TIÊU
# ===============================
def add_salt_pepper(image, prob=0.1):
    noisy = image.copy()
    for i in range(h):
        for j in range(w):
            r = np.random.rand()
            if r < prob / 2:
                noisy[i, j] = 0
            elif r < prob:
                noisy[i, j] = 255
    return noisy

img_noisy = add_salt_pepper(img)

# ===============================
# LỌC TRUNG BÌNH (5x5)
# ===============================
def mean_filter(image, k=5):
    pad = k // 2
    result = np.zeros_like(image)

    for i in range(pad, h - pad):
        for j in range(pad, w - pad):
            s = 0
            for m in range(-pad, pad + 1):
                for n in range(-pad, pad + 1):
                    s += int(image[i + m, j + n])
            result[i, j] = s // (k * k)
    return result

# ===============================
# LỌC TRUNG VỊ (5x5)
# ===============================
def median_filter(image, k=5):
    pad = k // 2
    result = np.zeros_like(image)

    for i in range(pad, h - pad):
        for j in range(pad, w - pad):
            window = []
            for m in range(-pad, pad + 1):
                for n in range(-pad, pad + 1):
                    window.append(int(image[i + m, j + n]))
            window.sort()
            result[i, j] = window[len(window) // 2]
    return result

# ===============================
# LỌC CỰC ĐẠI
# ===============================
def max_filter(image, k=5):
    pad = k // 2
    result = np.zeros_like(image)

    for i in range(pad, h - pad):
        for j in range(pad, w - pad):
            max_val = 0
            for m in range(-pad, pad + 1):
                for n in range(-pad, pad + 1):
                    val = int(image[i + m, j + n])
                    if val > max_val:
                        max_val = val
            result[i, j] = max_val
    return result

# ===============================
# LỌC CỰC TIỂU
# ===============================
def min_filter(image, k=5):
    pad = k // 2
    result = np.zeros_like(image)

    for i in range(pad, h - pad):
        for j in range(pad, w - pad):
            min_val = 255
            for m in range(-pad, pad + 1):
                for n in range(-pad, pad + 1):
                    val = int(image[i + m, j + n])
                    if val < min_val:
                        min_val = val
            result[i, j] = min_val
    return result

# ===============================
# THỰC HIỆN LỌC
# ===============================
mean_img   = mean_filter(img_noisy)
median_img = median_filter(img_noisy)
max_img    = max_filter(img_noisy)
min_img    = min_filter(img_noisy)

# ===============================
# HIỂN THỊ KẾT QUẢ
# ===============================
plt.figure(figsize=(14, 8))

plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title("Ảnh gốc")
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(img_noisy, cmap='gray')
plt.title("Ảnh nhiễu muối tiêu")
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(mean_img, cmap='gray')
plt.title("Lọc trung bình")
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(median_img, cmap='gray')
plt.title("Lọc trung vị")
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(max_img, cmap='gray')
plt.title("Lọc cực đại")
plt.axis('off')

plt.tight_layout()
plt.show()