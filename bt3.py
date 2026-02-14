import cv2
import numpy as np
import matplotlib.pyplot as plt

# ===============================
# ĐỌC ẢNH
# ===============================
img = cv2.imread("meme.jpg")
if img is None:
    print("Không đọc được ảnh")
    exit()

img = cv2.resize(img, (256, 256))
h, w, _ = img.shape
B, G, R = cv2.split(img)

# ===============================
# HISTOGRAM ẢNH MÀU
# ===============================
def compute_hist(channel):
    hist = np.zeros(256, dtype=int)
    for i in range(h):
        for j in range(w):
            hist[channel[i, j]] += 1
    return hist

hist_R = compute_hist(R)
hist_G = compute_hist(G)
hist_B = compute_hist(B)

plt.figure(figsize=(8, 5))
plt.plot(hist_R, 'r', label='Red')
plt.plot(hist_G, 'g', label='Green')
plt.plot(hist_B, 'b', label='Blue')
plt.title("Histogram ảnh màu (RGB)")
plt.xlabel("Mức xám")
plt.ylabel("Số pixel")
plt.legend()

plt.text(
    10, max(hist_R) * 0.9,
    "- Kênh R, G, B có phân bố khác nhau\n"
    "- Ảnh không bị bão hòa sáng/tối\n"
    "- Độ tương phản ở mức trung bình",
    fontsize=9, bbox=dict(facecolor='white', alpha=0.8)
)

plt.show()

# ===============================
# CHUYỂN SANG ẢNH XÁM
# ===============================
gray = np.zeros((h, w), dtype=np.uint8)
for i in range(h):
    for j in range(w):
        gray[i, j] = (int(R[i, j]) + int(G[i, j]) + int(B[i, j])) // 3

# ===============================
# HISTOGRAM ẢNH XÁM
# ===============================
hist_gray = np.zeros(256, dtype=int)
for i in range(h):
    for j in range(w):
        hist_gray[gray[i, j]] += 1

plt.figure(figsize=(8, 5))
plt.plot(hist_gray, color='black')
plt.title("Histogram ảnh xám")
plt.xlabel("Mức xám")
plt.ylabel("Số pixel")

plt.text(
    10, max(hist_gray) * 0.9,
    "- Histogram tập trung ở vùng trung tâm\n"
    "- Độ tương phản chưa cao\n"
    "- Ít pixel ở vùng sáng và tối",
    fontsize=9, bbox=dict(facecolor='white', alpha=0.8)
)

plt.show()

# ===============================
# CÂN BẰNG HISTOGRAM ẢNH XÁM
# ===============================
cdf = np.zeros(256)
cdf[0] = hist_gray[0]
for i in range(1, 256):
    cdf[i] = cdf[i - 1] + hist_gray[i]

cdf_min = cdf[cdf > 0][0]
total_pixel = h * w

mapping = np.zeros(256, dtype=np.uint8)
for i in range(256):
    mapping[i] = np.clip(
        round((cdf[i] - cdf_min) / (total_pixel - cdf_min) * 255),
        0, 255
    )

gray_eq = np.zeros_like(gray)
for i in range(h):
    for j in range(w):
        gray_eq[i, j] = mapping[gray[i, j]]

hist_gray_eq = np.zeros(256, dtype=int)
for i in range(h):
    for j in range(w):
        hist_gray_eq[gray_eq[i, j]] += 1

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.imshow(gray_eq, cmap='gray')
plt.title("Ảnh xám sau cân bằng Histogram")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.plot(hist_gray_eq, color='black')
plt.title("Histogram ảnh xám sau cân bằng")

plt.text(
    10, max(hist_gray_eq) * 0.9,
    "- Histogram trải đều hơn\n"
    "- Độ tương phản được cải thiện rõ\n"
    "- Chi tiết ảnh hiển thị tốt hơn",
    fontsize=9, bbox=dict(facecolor='white', alpha=0.8)
)

plt.show()

# ===============================
# CÂN BẰNG HISTOGRAM ẢNH MÀU (RGB)
# ===============================
def equalize_channel(channel):
    hist = np.zeros(256, dtype=int)
    for i in range(h):
        for j in range(w):
            hist[channel[i, j]] += 1

    cdf = np.zeros(256)
    cdf[0] = hist[0]
    for i in range(1, 256):
        cdf[i] = cdf[i - 1] + hist[i]

    cdf_min = cdf[cdf > 0][0]
    mapping = np.zeros(256, dtype=np.uint8)

    for i in range(256):
        mapping[i] = np.clip(
            round((cdf[i] - cdf_min) / (total_pixel - cdf_min) * 255),
            0, 255
        )

    result = np.zeros_like(channel)
    for i in range(h):
        for j in range(w):
            result[i, j] = mapping[channel[i, j]]
    return result

R_eq = equalize_channel(R)
G_eq = equalize_channel(G)
B_eq = equalize_channel(B)
img_eq = cv2.merge([B_eq, G_eq, R_eq])

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Ảnh màu gốc")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(img_eq, cv2.COLOR_BGR2RGB))
plt.title("Ảnh màu sau cân bằng Histogram (RGB)")
plt.axis('off')

plt.text(
    -230, img.shape[0] + 30,
    "Nhận xét:\n"
    "- Độ tương phản tăng\n"
    "- Màu sắc có thể bị biến đổi\n"
    "- RGB không tối ưu cho cân bằng màu",
    fontsize=9
)

plt.show()