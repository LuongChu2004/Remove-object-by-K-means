import cv2
import numpy as np
import matplotlib.pyplot as plt

# ===============================
# ĐỌC ẢNH
# ===============================
img = cv2.imread("meme.jpg")  # đổi thành đường dẫn ảnh của bạn
if img is None:
    print("Không đọc được ảnh!")
    exit()

# ===============================
# a) TÁCH KÊNH MÀU & ẢNH XÁM
# ===============================
B, G, R = cv2.split(img)

# Ảnh xám theo công thức đề bài
gray = 0.299 * R + 0.578 * G + 0.114 * B
gray = gray.astype(np.uint8)

# ===============================
# b) BIẾN ĐỔI ĐỘ SÁNG, TƯƠNG PHẢN
# ===============================
def change_brightness(channel, value):
    channel = channel.astype(np.int16)   # chuyển sang int
    result = channel + value
    result = np.clip(result, 0, 255)
    return result.astype(np.uint8)

def change_contrast(channel, alpha, beta=0):
    channel = channel.astype(np.int16)
    result = alpha * channel + beta
    result = np.clip(result, 0, 255)
    return result.astype(np.uint8)

# Tăng sáng kênh R
R_bright = change_brightness(R, 50)

# Giảm sáng kênh B
B_dark = change_brightness(B, -50)

# Tăng tương phản kênh G
G_contrast = change_contrast(G, 1.5)

# Ghép ảnh sau biến đổi
img_bgr_new = cv2.merge([B_dark, G_contrast, R_bright])

# ===============================
# c) CÁC PHÉP BIẾN ĐỔI HÀM CHUYỂN
# ===============================

# 1. Ảnh âm bản
negative = 255 - img

# 2. Biến đổi Log
c = 255 / np.log(1 + np.max(img))
log_img = c * np.log(1 + img)
log_img = np.uint8(log_img)

# 3. Biến đổi Gamma (hàm mũ)
gamma = 2.0
img_norm = img / 255.0
gamma_img = np.power(img_norm, gamma)
gamma_img = np.uint8(gamma_img * 255)

# ===============================
# HIỂN THỊ KẾT QUẢ
# ===============================
plt.figure(figsize=(15, 10))

plt.subplot(3, 3, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Ảnh gốc")
plt.axis("off")

plt.subplot(3, 3, 2)
plt.imshow(B, cmap="gray")
plt.title("Kênh B")
plt.axis("off")

plt.subplot(3, 3, 3)
plt.imshow(G, cmap="gray")
plt.title("Kênh G")
plt.axis("off")

plt.subplot(3, 3, 4)
plt.imshow(R, cmap="gray")
plt.title("Kênh R")
plt.axis("off")

plt.subplot(3, 3, 5)
plt.imshow(gray, cmap="gray")
plt.title("Ảnh xám")
plt.axis("off")

plt.subplot(3, 3, 6)
plt.imshow(cv2.cvtColor(img_bgr_new, cv2.COLOR_BGR2RGB))
plt.title("Biến đổi sáng & tương phản")
plt.axis("off")

plt.subplot(3, 3, 7)
plt.imshow(cv2.cvtColor(negative, cv2.COLOR_BGR2RGB))
plt.title("Ảnh âm bản")
plt.axis("off")

plt.subplot(3, 3, 8)
plt.imshow(cv2.cvtColor(log_img, cv2.COLOR_BGR2RGB))
plt.title("Biến đổi Log")
plt.axis("off")

plt.subplot(3, 3, 9)
plt.imshow(cv2.cvtColor(gamma_img, cv2.COLOR_BGR2RGB))
plt.title("Biến đổi Gamma")
plt.axis("off")

plt.tight_layout()
plt.show()