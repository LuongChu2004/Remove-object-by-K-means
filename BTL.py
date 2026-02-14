import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk

class KMeansApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Tách Object bằng K-Means")
        self.root.geometry("1000x600")

        self.img = None
        self.tk_img = None
        self.points = []
        self.drawing = False

        self.create_gui()

    # ===== GUI =====
    def create_gui(self):

        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True)

        # Panel trái (ảnh)
        self.canvas = tk.Canvas(main, bg="black")
        self.canvas.pack(side="left", fill="both", expand=True)

        # Panel phải (control)
        control = ttk.Frame(main, width=200)
        control.pack(side="right", fill="y", padx=10)

        ttk.Label(control, text="Công cụ", font=("Arial", 14)).pack(pady=10)

        ttk.Button(control, text="Chọn ảnh",
                   command=self.open_image).pack(fill="x", pady=5)

        ttk.Button(control, text="Tách Object",
                   command=self.process).pack(fill="x", pady=5)

        ttk.Button(control, text="Reset",
                   command=self.reset).pack(fill="x", pady=5)

        self.status = ttk.Label(control, text="Sẵn sàng")
        self.status.pack(pady=20)

        # Mouse draw
        self.canvas.bind("<ButtonPress-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.stop_draw)

    # ===== Load ảnh =====
    def open_image(self):
        path = filedialog.askopenfilename()
        if not path:
            return

        self.img = cv2.imread(path)
        self.img = cv2.resize(self.img, (700, 500))

        rgb = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        self.tk_img = ImageTk.PhotoImage(im)

        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)
        self.status.config(text="Đã load ảnh")

    # ===== Vẽ biên =====
    def start_draw(self, event):
        self.points = [(event.x, event.y)]
        self.drawing = True

    def draw(self, event):
        if self.drawing:
            self.points.append((event.x, event.y))
            self.canvas.create_line(
                self.points[-2][0], self.points[-2][1],
                event.x, event.y,
                fill="lime", width=2
            )

    def stop_draw(self, event):
        self.drawing = False
        self.status.config(text="Đã chọn vùng")

    # ===== KMeans thủ công =====
    def kmeans_manual(self, pixels, k=2, max_iter=100):
        np.random.seed(42)
        centers = pixels[np.random.choice(len(pixels), k, replace=False)]

        for _ in range(max_iter):
            dist = np.linalg.norm(
                pixels[:, None] - centers[None, :], axis=2)
            labels = np.argmin(dist, axis=1)

            new_centers = np.array([
                pixels[labels == i].mean(axis=0)
                if np.any(labels == i) else centers[i]
                for i in range(k)
            ])

            if np.allclose(centers, new_centers):
                break

            centers = new_centers

        return labels, centers

    # ===== Tách object =====
    def process(self):
        if self.img is None or len(self.points) < 3:
            self.status.config(text="Chưa chọn vùng")
            return

        mask = np.zeros(self.img.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.array(self.points)], 255)

        pixels = self.img[mask == 255].astype(np.float32)

        labels, centers = self.kmeans_manual(pixels)

        object_cluster = np.argmax(np.sum(centers, axis=1))

        obj_mask = np.zeros_like(mask)
        obj_mask[mask == 255] = (labels == object_cluster) * 255

        obj = self.img.copy()
        obj[obj_mask == 0] = 0

        bg = self.img.copy()
        bg[obj_mask == 255] = 0

        cv2.imshow("Object", obj)
        cv2.imshow("Background", bg)

        self.status.config(text="Đã tách xong")

    def reset(self):
        self.canvas.delete("all")
        self.points = []
        self.status.config(text="Reset xong")


root = tk.Tk()
app = KMeansApp(root)
root.mainloop()
