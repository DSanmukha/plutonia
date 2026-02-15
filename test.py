"""
PLUTONIA - STAGE DEMO VERSION
Big Screen AI Digit Recognition
"""

import numpy as np
import tkinter as tk
from PIL import Image, ImageDraw
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# =========================
# LOAD + TRAIN MODEL
# =========================

print("Loading MNIST...")
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0

model = models.Sequential([
    layers.Reshape((28, 28, 1), input_shape=(28, 28)),
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Training...")
model.fit(x_train, y_train, epochs=3, validation_data=(x_test, y_test))
print("Model Ready!")


# =========================
# DRAWING CANVAS
# =========================

class DrawingCanvas(tk.Canvas):
    def __init__(self, parent, size=500):
        super().__init__(
            parent,
            width=size,
            height=size,
            bg="black",
            highlightthickness=0
        )

        self.size = size
        self.brush_size = 18
        self.bind("<B1-Motion>", self.draw)

        self.image = Image.new("L", (size, size), 255)
        self.draw_image = ImageDraw.Draw(self.image)

    def draw(self, event):
        r = self.brush_size
        x, y = event.x, event.y

        self.create_oval(
            x-r, y-r, x+r, y+r,
            fill="white",
            outline="white"
        )

        self.draw_image.ellipse(
            [x-r, y-r, x+r, y+r],
            fill=0
        )

    def get_processed_image(self):
        img = self.image.resize((28, 28))
        img_array = np.array(img)

        img_array = 255 - img_array
        img_array = img_array / 255.0

        return img_array.reshape(1, 28, 28)

    def clear(self):
        self.delete("all")
        self.image = Image.new("L", (self.size, self.size), 255)
        self.draw_image = ImageDraw.Draw(self.image)


# =========================
# MAIN APP
# =========================

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Digit Recognition - Plutonia Demo")
        self.root.configure(bg="#111111")

        # Fullscreen
        self.root.state("zoomed")

        self.build_ui()

    def build_ui(self):

        title = tk.Label(
            self.root,
            text="AI Digit Recognition",
            font=("Arial", 40, "bold"),
            fg="#00FFFF",
            bg="#111111"
        )
        title.pack(pady=20)

        main_frame = tk.Frame(self.root, bg="#111111")
        main_frame.pack(expand=True)

        # LEFT SIDE - Canvas
        self.canvas = DrawingCanvas(main_frame)
        self.canvas.grid(row=0, column=0, padx=50)

        # RIGHT SIDE - Prediction + Graph
        right_frame = tk.Frame(main_frame, bg="#111111")
        right_frame.grid(row=0, column=1)

        self.prediction_label = tk.Label(
            right_frame,
            text="?",
            font=("Arial", 160, "bold"),
            fg="#00FFAA",
            bg="#111111"
        )
        self.prediction_label.pack(pady=20)

        # Chart
        self.figure, self.ax = plt.subplots(figsize=(6,4))
        self.figure.patch.set_facecolor('#111111')
        self.ax.set_facecolor('#111111')

        self.ax.set_xticks(range(10))
        self.ax.set_ylim(0, 1)
        self.ax.tick_params(colors='white')
        self.ax.spines[:].set_color('white')

        self.bars = self.ax.bar(range(10), [0]*10)

        self.chart = FigureCanvasTkAgg(self.figure, right_frame)
        self.chart.get_tk_widget().pack()

        # Buttons
        button_frame = tk.Frame(self.root, bg="#111111")
        button_frame.pack(pady=30)

        tk.Button(
            button_frame,
            text="PREDICT",
            font=("Arial", 20, "bold"),
            bg="#00FFFF",
            width=15,
            command=self.predict
        ).pack(side=tk.LEFT, padx=30)

        tk.Button(
            button_frame,
            text="CLEAR",
            font=("Arial", 20, "bold"),
            bg="#FF4444",
            width=15,
            command=self.clear
        ).pack(side=tk.LEFT, padx=30)

    def predict(self):
        img = self.canvas.get_processed_image()
        predictions = model.predict(img, verbose=0)[0]

        digit = np.argmax(predictions)
        self.prediction_label.config(text=str(digit))

        for i, bar in enumerate(self.bars):
            bar.set_height(predictions[i])

        self.chart.draw()

    def clear(self):
        self.canvas.clear()
        self.prediction_label.config(text="?")

        for bar in self.bars:
            bar.set_height(0)

        self.chart.draw()


# =========================
# RUN
# =========================

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
