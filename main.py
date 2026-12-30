import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import numpy as np
from PIL import Image, ImageTk, ImageOps

from transformations import (
    scaling_matrix,
    rotation_matrix,
    reflection_matrix,
    shearing_matrix
)

from image_processor import transform_image


class ImageTransformationApp:

    def __init__(self, root):

        self.root = root
        self.root.title("Image Transformation | Linear Algebra")
        self.root.geometry("1150x750")
        self.root.minsize(1000, 680)
        self.root.configure(bg="#101827")

        self.original_image = None
        self.transformed_image = None

        style = ttk.Style()
        style.theme_use("clam")

        style.configure(
            "TButton",
            font=("Segoe UI", 11),
            padding=8
        )


        style.configure(
            "TButton",
            background="#0284C7",
            foreground="#FFFFFF",
            borderwidth=0,
            font=("Segoe UI", 10, "bold"),
            padding=(12, 10)
        )

        style.map(
            "TButton",
            background=[
                ("pressed", "#0369A1"),
                ("active", "#0EA5E9")
            ]
        )

        style.configure(
            "TEntry",
            fieldbackground="#0F172A",
            foreground="#FFFFFF",
            insertcolor="#FFFFFF",
            padding=6
        )

        style.configure(
            "TCombobox",
            fieldbackground="#0F172A",
            background="#0284C7",
            foreground="#FFFFFF",
            arrowcolor="#FFFFFF",
            padding=6
        )

        style.map(
            "TCombobox",
            fieldbackground=[("readonly", "#0F172A")],
            foreground=[("readonly", "#FFFFFF")],
            selectbackground=[("readonly", "#0F172A")],
            selectforeground=[("readonly", "#FFFFFF")]
        )

        self.root.option_add(
            "*TCombobox*Listbox.background", "#1E293B"
        )

        self.root.option_add(
            "*TCombobox*Listbox.foreground", "#FFFFFF"
        )

        self.root.option_add(
            "*TCombobox*Listbox.selectBackground", "#0284C7"
        )

        self.create_interface()

        sample = Path("outputs/original.png")

        if sample.exists():
            with Image.open(sample) as image:
                self.original_image = image.convert("RGB")

            self.show_image(
                self.original_image,
                self.original_preview
            )

            self.status.set("Sample image loaded.")


    def create_interface(self):

        tk.Label(
            self.root,
            text="IMAGE TRANSFORMATION",
            font=("Segoe UI", 28, "bold"),
            bg="#101827",
            fg="#38BDF8"
        ).pack(pady=(20, 5))

        tk.Label(
            self.root,
            text="Linear Algebra Visualization System",
            font=("Segoe UI", 12),
            bg="#101827",
            fg="#94A3B8"
        ).pack()

        controls = tk.Frame(self.root, bg="#1E293B")
        controls.pack(fill="x", padx=20, pady=20)

        ttk.Button(
            controls,
            text="Open Image",
            command=self.open_image
        ).grid(row=0, column=0, padx=10, pady=15)

        self.operation = ttk.Combobox(
            controls,
            values=[
                "Scaling",
                "Rotation",
                "Reflection X",
                "Reflection Y",
                "Reflection Origin",
                "Shearing"
            ],
            state="readonly",
            width=20
        )

        self.operation.grid(row=0, column=1, padx=10)
        self.operation.set("Scaling")
        self.operation.bind(
            "<<ComboboxSelected>>",
            self.update_parameters
        )

        self.label1 = tk.Label(
            controls,
            text="Scale X:",
            bg="#1E293B",
            fg="white"
        )

        self.label1.grid(row=0, column=2)

        self.value1 = ttk.Entry(controls, width=8)
        self.value1.grid(row=0, column=3, padx=8)
        self.value1.insert(0, "2")

        self.label2 = tk.Label(
            controls,
            text="Scale Y:",
            bg="#1E293B",
            fg="white"
        )

        self.label2.grid(row=0, column=4)

        self.value2 = ttk.Entry(controls, width=8)
        self.value2.grid(row=0, column=5, padx=8)
        self.value2.insert(0, "2")

        ttk.Button(
            controls,
            text="Apply Transformation",
            command=self.apply_transformation
        ).grid(row=0, column=6, padx=10)

        ttk.Button(
            controls,
            text="Save Image",
            command=self.save_image
        ).grid(row=0, column=7, padx=10)


        ttk.Button(
            controls,
            text="Reset",
            command=self.reset_transformation
        ).grid(row=0, column=8, padx=8)

        panels = tk.Frame(self.root, bg="#101827")
        panels.pack(fill="both", expand=True, padx=20)

        panels.columnconfigure(0, weight=1, uniform="panel")
        panels.columnconfigure(1, weight=1, uniform="panel")
        panels.rowconfigure(0, weight=1)

        left = tk.Frame(panels, bg="#1E293B")
        left.grid(row=0, column=0, sticky="nsew", padx=5)

        right = tk.Frame(panels, bg="#1E293B")
        right.grid(row=0, column=1, sticky="nsew", padx=5)

        tk.Label(
            left,
            text="ORIGINAL IMAGE",
            font=("Segoe UI", 15, "bold"),
            bg="#1E293B",
            fg="white"
        ).pack(pady=15)

        tk.Label(
            right,
            text="TRANSFORMED IMAGE",
            font=("Segoe UI", 15, "bold"),
            bg="#1E293B",
            fg="white"
        ).pack(pady=15)

        self.original_preview = tk.Label(
            left,
            text="Open an image to begin",
            bg="#1E293B",
            fg="#94A3B8"
        )

        self.original_preview.pack(expand=True)

        self.result_preview = tk.Label(
            right,
            text="Transformation result",
            bg="#1E293B",
            fg="#94A3B8"
        )

        self.result_preview.pack(expand=True)


        matrix_frame = tk.Frame(self.root, bg="#1E293B")
        matrix_frame.pack(
            side="bottom", fill="x",
            padx=25, pady=8, before=panels
        )

        matrix_frame.columnconfigure(0, weight=1)
        matrix_frame.columnconfigure(1, weight=2)
        matrix_frame.columnconfigure(2, weight=1)

        tk.Label(
            matrix_frame,
            text="TRANSFORMATION MATRIX",
            font=("Segoe UI", 12, "bold"),
            bg="#1E293B",
            fg="#38BDF8"
        ).grid(row=0, column=0, pady=8)

        self.matrix_display = tk.Label(
            matrix_frame,
            font=("Consolas", 16),
            bg="#1E293B",
            fg="white"
        )
        self.matrix_display.grid(row=1, column=0, pady=8)

        tk.Label(
            matrix_frame,
            text="MATHEMATICAL ANALYSIS",
            font=("Segoe UI", 12, "bold"),
            bg="#1E293B",
            fg="#38BDF8"
        ).grid(row=0, column=1, pady=8)

        self.analysis_display = tk.Label(
            matrix_frame,
            font=("Consolas", 11),
            bg="#1E293B",
            fg="white",
            justify="left"
        )
        self.analysis_display.grid(row=1, column=1, pady=8)

        tk.Label(
            matrix_frame,
            text="INVERSE MATRIX",
            font=("Segoe UI", 12, "bold"),
            bg="#1E293B",
            fg="#38BDF8"
        ).grid(row=0, column=2, pady=8)

        self.inverse_display = tk.Label(
            matrix_frame,
            font=("Consolas", 16),
            bg="#1E293B",
            fg="white"
        )
        self.inverse_display.grid(row=1, column=2, pady=8)

        self.status = tk.StringVar(value="Ready")

        tk.Label(
            self.root,
            textvariable=self.status,
            bg="#101827",
            fg="#38BDF8",
            font=("Segoe UI", 10)
        ).pack(side="bottom", before=matrix_frame, pady=5)

        self.show_matrix_details(np.eye(2))


    def show_matrix_details(self, matrix):

        determinant = np.linalg.det(matrix)
        inverse = np.linalg.inv(matrix)

        point = np.array([2, 3])
        result = matrix @ point

        self.matrix_display.configure(
            text=np.array2string(
                np.round(matrix, 3),
                suppress_small=True
            )
        )

        self.inverse_display.configure(
            text=np.array2string(
                np.round(inverse, 3),
                suppress_small=True
            )
        )

        self.analysis_display.configure(
            text=(
                f"Determinant: {determinant:.3f}\n"
                f"Area Scale Factor: {abs(determinant):.3f}\n"
                f"Point: (2, 3)\n"
                f"Result: ({result[0]:.3f}, {result[1]:.3f})"
            )
        )


    def update_parameters(self, event=None):

        operation = self.operation.get()

        settings = {
            "Scaling": ("Scale X:", "Scale Y:", "2", "2"),
            "Rotation": ("Angle:", "-", "90", ""),
            "Shearing": ("Shear X:", "Shear Y:", "0.5", "0")
        }

        self.value1.configure(state="normal")
        self.value2.configure(state="normal")

        self.value1.delete(0, tk.END)
        self.value2.delete(0, tk.END)

        if operation in settings:

            label1, label2, value1, value2 = settings[operation]

            self.label1.configure(text=label1)
            self.label2.configure(text=label2)

            self.value1.insert(0, value1)
            self.value2.insert(0, value2)

            if operation == "Rotation":
                self.value2.configure(state="disabled")

        else:

            self.label1.configure(text="-")
            self.label2.configure(text="-")

            self.value1.configure(state="disabled")
            self.value2.configure(state="disabled")


    def open_image(self):

        path = filedialog.askopenfilename(
            filetypes=[
                ("Image Files", "*.png *.jpg *.jpeg *.bmp *.webp")
            ]
        )

        if not path:
            return

        try:

            with Image.open(path) as image:
                self.original_image = ImageOps.exif_transpose(
                    image
                ).convert("RGB")

            self.transformed_image = None

            self.show_image(
                self.original_image,
                self.original_preview
            )

            self.result_preview.configure(
                image="",
                text="Transformation result"
            )

            self.result_preview.image = None

            self.show_matrix_details(np.eye(2))

            self.status.set(
                f"Image loaded: {self.original_image.size}"
            )

        except Exception as error:
            messagebox.showerror("Error", str(error))


    def show_image(self, image, label):

        preview = image.copy()
        preview.thumbnail((420, 230))

        photo = ImageTk.PhotoImage(preview)

        label.configure(image=photo, text="")
        label.image = photo


    def apply_transformation(self):

        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        try:

            operation = self.operation.get()

            if operation == "Scaling":

                sx = float(self.value1.get())
                sy = float(self.value2.get())

                if sx <= 0 or sy <= 0:
                    raise ValueError(
                        "Scale values must be positive."
                    )

                matrix = scaling_matrix(sx, sy)

            elif operation == "Rotation":

                angle = float(self.value1.get())
                matrix = rotation_matrix(angle)

            elif operation == "Reflection X":

                matrix = reflection_matrix("x")

            elif operation == "Reflection Y":

                matrix = reflection_matrix("y")

            elif operation == "Reflection Origin":

                matrix = reflection_matrix("origin")

            elif operation == "Shearing":

                shx = float(self.value1.get())
                shy = float(self.value2.get())

                matrix = shearing_matrix(shx, shy)

            if not np.isfinite(matrix).all():
                raise ValueError("Enter valid finite numbers.")

            if abs(np.linalg.det(matrix)) < 0.00000001:
                raise ValueError("Matrix is not invertible.")

            dimensions = np.abs(matrix) @ np.array(
                self.original_image.size
            )

            if min(dimensions) < 1:
                raise ValueError("Resulting image is too small.")

            if max(dimensions) > 8000 or np.prod(
                np.ceil(dimensions)
            ) > 25000000:
                raise ValueError("Resulting image is too large.")

            self.transformed_image = transform_image(
                self.original_image,
                matrix
            )

            self.show_image(
                self.transformed_image,
                self.result_preview
            )

            self.show_matrix_details(matrix)

            self.status.set(
                f"{operation} completed | "
                f"Original: {self.original_image.size} | "
                f"Result: {self.transformed_image.size}"
            )

        except Exception as error:

            messagebox.showerror("Error", str(error))



    def reset_transformation(self):

        self.transformed_image = None

        self.operation.set("Scaling")
        self.update_parameters()

        self.result_preview.configure(
            image="",
            text="Transformation result"
        )

        self.result_preview.image = None

        self.show_matrix_details(np.eye(2))

        self.status.set("Transformation reset successfully.")


    def save_image(self):

        if self.transformed_image is None:

            messagebox.showwarning(
                "Warning",
                "Apply a transformation first."
            )

            return

        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[
                ("PNG Image", "*.png"),
                ("JPEG Image", "*.jpg")
            ]
        )

        if path:

            try:
                self.transformed_image.save(path)
                self.status.set("Image saved successfully.")

            except Exception as error:
                messagebox.showerror("Error", str(error))


if __name__ == "__main__":

    root = tk.Tk()
    app = ImageTransformationApp(root)
    root.mainloop()
