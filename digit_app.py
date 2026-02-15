"""
TensorFlow MNIST Digit Recognition
Linear Algebra Demo Version
"""

import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw
import tensorflow as tf
from tensorflow.keras import layers, models


# =====================================
# LOAD + TRAIN MODEL
# =====================================

print("Loading MNIST dataset...")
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

print("Training model (first run may take 1-2 minutes)...")
model.fit(x_train, y_train, epochs=3, validation_data=(x_test, y_test))
print("Training complete!")


# =====================================
# DRAWING CANVAS
# =====================================

class DrawingCanvas(tk.Canvas):
    def __init__(self, parent, size=280):
        super().__init__(
            parent,
            width=size,
            height=size,
            bg="white",
            highlightthickness=2,
            highlightbackground="gray"
        )

        self.size = size
        self.brush_size = 12

        self.bind("<B1-Motion>", self.draw)

        # PIL image for processing
        self.image = Image.new("L", (size, size), 255)
        self.draw_image = ImageDraw.Draw(self.image)

    def draw(self, event):
        r = self.brush_size
        x, y = event.x, event.y

        self.create_oval(
            x-r, y-r, x+r, y+r,
            fill="black",
            outline="black"
        )

        self.draw_image.ellipse(
            [x-r, y-r, x+r, y+r],
            fill=0
        )

    def get_processed_image(self):
        img = self.image.resize((28, 28))
        img_array = np.array(img)

        # Invert (MNIST is white digit on black)
        img_array = 255 - img_array

        img_array = img_array / 255.0

        return img_array.reshape(1, 28, 28)

    def clear(self):
        self.delete("all")
        self.image = Image.new("L", (self.size, self.size), 255)
        self.draw_image = ImageDraw.Draw(self.image)


# =====================================
# MAIN APP
# =====================================

class DigitRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Digit Recognition - TensorFlow (Linear Algebra Demo)")
        self.root.resizable(False, False)

        self._build_ui()

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0)

        title = ttk.Label(
            main_frame,
            text="Draw a Digit (0-9)",
            font=("Arial", 16, "bold")
        )
        title.grid(row=0, column=0, pady=(0, 10))

        self.canvas = DrawingCanvas(main_frame)
        self.canvas.grid(row=1, column=0, pady=10)

        result_frame = ttk.LabelFrame(
            main_frame,
            text="Prediction",
            padding="10"
        )
        result_frame.grid(row=2, column=0, pady=10)

        self.result_label = ttk.Label(
            result_frame,
            text="Draw something...",
            font=("Arial", 28, "bold"),
            foreground="blue"
        )
        self.result_label.pack()

        self.confidence_label = ttk.Label(
            result_frame,
            text="",
            font=("Arial", 10)
        )
        self.confidence_label.pack()

        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=3, column=0, pady=10)

        ttk.Button(
            control_frame,
            text="Predict",
            command=self.predict
        ).pack(side=tk.LEFT, padx=5)

        ttk.Button(
            control_frame,
            text="Clear",
            command=self.clear
        ).pack(side=tk.LEFT, padx=5)

    def predict(self):
        img = self.canvas.get_processed_image()
        predictions = model.predict(img, verbose=0)

        digit = np.argmax(predictions)
        confidence = np.max(predictions)

        self.result_label.config(text=str(digit))
        self.confidence_label.config(
            text=f"Confidence: {confidence*100:.2f}%"
        )

    def clear(self):
        self.canvas.clear()
        self.result_label.config(text="Draw something...")
        self.confidence_label.config(text="")


# =====================================
# RUN
# =====================================

if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognitionApp(root)
    root.mainloop()
