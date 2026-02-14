import cv2
import numpy as np

# Đọc ảnh
image = cv2.imread("meme.jpg")
pixel_values = image.reshape((-1, 3))
pixel_values = np.float32(pixel_values)

# Số cụm, số vòng lặp
k, max_iter = 3, 100

# 1. Khởi tạo ngẫu nhiên k tâm cụm từ dữ liệu
np.random.seed(42)
random_indices = np.random.choice(len(pixel_values), k, replace=False)
centers = pixel_values[random_indices]

for i in range(max_iter):
    # 2. Gán nhãn: tìm tâm gần nhất cho từng pixel
    distances = np.linalg.norm(pixel_values[:, None] - centers[None, :], axis=2)
    labels = np.argmin(distances, axis=1)

    # 3. Tính lại tâm cụm
    new_centers = np.array([
        pixel_values[labels == j].mean(axis=0) if np.any(labels == j)
        else centers[j]
        for j in range(k)
    ])

    # 4. Kiểm tra hội tụ
    if np.allclose(centers, new_centers, atol=1e-4):
        break

    centers = new_centers

# Chuyển tâm cụm về giá trị 8-bit
centers = np.uint8(centers)

# Thay mỗi điểm ảnh bằng tâm cụm tương ứng
segmented_image = centers[labels]
segmented_image = segmented_image.reshape(image.shape)

# Hiển thị
cv2.imshow("Segmented Image (Custom K-means)", segmented_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
