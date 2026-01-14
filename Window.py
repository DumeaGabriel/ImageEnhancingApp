from tkinter import *
from customtkinter import filedialog
from CTkMessagebox import CTkMessagebox
import customtkinter

import numpy as np

from PIL import Image, ImageTk
from ikomia.dataprocess.workflow import Workflow

import GrayScale
from SwinIR_API import SwinIR_Process
# My Scripts
import MyDatabase
import Blurs
from CNN_Prediction import enhance_image


class App:
    def __init__(self, master):
        self.master = master
        self.master.title('ImagiPro')
        self.master.geometry('600x350')
        self.username=None
        self.image=None
        self.original_img=None
        self.main_page()

    # def login_page(self, event=None):
    #     self.master.geometry('600x350')
    #     for i in self.master.winfo_children():
    #         i.destroy()
    #
    #     self.username_label = customtkinter.CTkLabel(self.master, text="Username:")
    #     self.username_label.pack(fill=customtkinter.BOTH, padx=20, pady=5)
    #
    #     self.username_entry = customtkinter.CTkEntry(self.master)
    #     self.username_entry.pack(fill=customtkinter.BOTH, padx=100, pady=5)
    #
    #     self.password_label = customtkinter.CTkLabel(self.master, text="Password:")
    #     self.password_label.pack(fill=customtkinter.BOTH, padx=20, pady=5)
    #
    #     self.password_entry = customtkinter.CTkEntry(self.master, show="*")
    #     self.password_entry.pack(fill=customtkinter.BOTH, padx=100, pady=5)
    #
    #     self.login_button = customtkinter.CTkButton(self.master, text="Login", command=self.login)
    #     self.login_button.pack(fill=customtkinter.BOTH, padx=150, pady=10)
    #
    #     # Message label to display authentication status
    #     self.message_label = customtkinter.CTkLabel(self.master, text="", padx=10, pady=5)
    #     self.message_label.pack(fill=customtkinter.BOTH, padx=150, pady=5)
    #
    #     self.register_text = customtkinter.CTkLabel(self.master, text="Don't have an account? Click here to register.",
    #                                                 cursor="hand2")
    #     self.register_text.pack(fill=customtkinter.BOTH, padx=150, pady=10)
    #     self.register_text.bind("<Button-1>", self.register_page)
    #
    # def login(self):
    #     username = self.username_entry.get()
    #     password = self.password_entry.get()
    #
    #     ok, message = MyDatabase.Login(username, password)
    #     if ok:
    #         print("Login Successful")
    #         self.username=username
    #         self.main_page()
    #     else:
    #         self.message_label.configure(text=message, text_color="red")
    #
    # def register_page(self, event=None):
    #     for i in self.master.winfo_children():
    #         i.destroy()
    #
    #     self.username_label = customtkinter.CTkLabel(self.master, text="Username:")
    #     self.username_label.pack(fill=customtkinter.BOTH, padx=20, pady=5)
    #
    #     self.username_entry = customtkinter.CTkEntry(self.master)
    #     self.username_entry.pack(fill=customtkinter.BOTH, padx=100, pady=5)
    #
    #     self.email_label = customtkinter.CTkLabel(self.master, text="Email:")
    #     self.email_label.pack(fill=customtkinter.BOTH, padx=20, pady=5)
    #
    #     self.email_entry = customtkinter.CTkEntry(self.master)
    #     self.email_entry.pack(fill=customtkinter.BOTH, padx=100, pady=5)
    #
    #     self.password_label = customtkinter.CTkLabel(self.master, text="Password:")
    #     self.password_label.pack(fill=customtkinter.BOTH, padx=20, pady=5)
    #
    #     self.password_entry = customtkinter.CTkEntry(self.master, show="*")
    #     self.password_entry.pack(fill=customtkinter.BOTH, padx=100, pady=5)
    #
    #     self.register_button = customtkinter.CTkButton(self.master, text="Register", command=self.register)
    #     self.register_button.pack(fill=customtkinter.BOTH, padx=150, pady=10)
    #
    #     self.message_label = customtkinter.CTkLabel(self.master, text="", padx=10, pady=5)
    #     self.message_label.pack(fill=customtkinter.BOTH, padx=150, pady=5)
    #
    #     self.login_text = customtkinter.CTkLabel(self.master, text="Already have an account? Click here to login.",
    #                                              cursor="hand2")
    #     self.login_text.pack(fill=customtkinter.BOTH, padx=150, pady=10)
    #     self.login_text.bind("<Button-1>", self.login_page)
    #
    # def register(self):
    #     username = self.username_entry.get()
    #     email = self.email_entry.get()
    #     password = self.password_entry.get()
    #
    #     insert_id, message = MyDatabase.insert_user(username,email, password)
    #     if insert_id:
    #         print("Registration Successful")
    #         self.username=username
    #         self.main_page()
    #     else:
    #         self.message_label.configure(text=message, text_color="red")

    def main_page(self):
        for widget in self.master.winfo_children():
            widget.destroy()

        self.wf = Workflow()
        self.swinir = self.wf.add_task(name="infer_swinir_super_resolution", auto_connect=True)

        # Set the window to be in the middle of the screen
        screen_width = self.master.winfo_screenwidth()
        screen_height = self.master.winfo_screenheight()
        window_width = 1920
        window_height = 1080
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        self.master.geometry(f"{window_width}x{window_height}+{x}+{y}")

        topbar_frame = customtkinter.CTkFrame(master=self.master, fg_color="#030133", height=50)
        topbar_frame.pack(side=TOP, fill=X)

        # self.logout_button = customtkinter.CTkButton(topbar_frame, text="Logout", command=self.login_page)
        # self.logout_button.place(relx=1, rely=0.5, anchor=E, x=-20, y=0)

        self.upload_photo = customtkinter.CTkButton(topbar_frame, text="Load Photo", command=self.load_photo)
        self.upload_photo.place(relx=0, rely=0.5, anchor=W, x=20, y=0)
        self.reset_image_button = customtkinter.CTkButton(topbar_frame, text="Reset Photo", command=self.reset_photo)
        self.reset_image_button.place(relx=0, rely=0.5, anchor=W, x=175, y=0)
        self.save_image_button =customtkinter.CTkButton(topbar_frame, text="Save", command=self.save_photo)
        self.save_image_button.place(relx=0, rely=0.5, anchor=W, x=330, y=0)

        middle_frame = customtkinter.CTkFrame(master=self.master, width=1800, height=600)
        middle_frame.place(relx=0, rely=0, anchor=W, x=50, y=400)

        left_buttons_frame = customtkinter.CTkFrame(master=middle_frame, width=300, height=500)
        left_buttons_frame.place(relx=0, rely=0.5, anchor=W, x=50, y=0)

        Blur_Button = customtkinter.CTkButton(left_buttons_frame, text="Blur", command=self.Show_Blur, width=200)
        Blur_Button.pack(pady=10)

        Polarizare = customtkinter.CTkButton(left_buttons_frame, text="Polarizare", command=self.Polarizare_Imagine,width=200)
        Polarizare.pack(pady=10)

        Black_White_Button = customtkinter.CTkButton(left_buttons_frame, text="Grayscale", command=self.Turn_Black_White,width=200)
        Black_White_Button.pack(pady=10)

        right_buttons_frame = customtkinter.CTkFrame(master=middle_frame, width=300, height=500)
        right_buttons_frame.place(relx=1, rely=0.5, anchor=E, x=-50, y=0)

        # show_my_filters_button=customtkinter.CTkButton(right_buttons_frame, text="My Filters", command=self.My_Filters,width=200)
        # show_my_filters_button.pack(pady=10)

        enhance_button = customtkinter.CTkButton(right_buttons_frame, text="Enhance",command=self.enhance_image,width=200,height=100)
        enhance_button.pack(pady=10)

        # swinIR_button = customtkinter.CTkButton(right_buttons_frame, text="SwinIR", command= self.SwinIR_Porcess, width=200)
        # swinIR_button.pack(pady=10)
        # create_filter_button = customtkinter.CTkButton(right_buttons_frame, text="Create", command=self.Create_Filter_Window,width=200)
        # create_filter_button.pack(pady=10)

        left_x = left_buttons_frame.winfo_width() + 50
        right_x = middle_frame.winfo_width() - right_buttons_frame.winfo_width() - 50
        image_x = (left_x + right_x) // 2

        self.image_frame = customtkinter.CTkFrame(master=middle_frame, width=800, height=500)
        self.image_frame.place(relx=0.5, rely=0.1, anchor=N, x=image_x)

        self.bottom_frame = customtkinter.CTkFrame(master=self.master, width=1800, height=300)
        self.bottom_frame.place(relx=0.5, rely=1, anchor=S, y=-40)

    def show_image(self):
        for widget in self.image_frame.winfo_children():
            widget.destroy()

        if self.image:
            image = Image.open(self.image)
            my_image = customtkinter.CTkImage(image, size=(800, 500))
            image_label = customtkinter.CTkLabel(self.image_frame, text="", image=my_image)
            image_label.pack(pady=10)

    def show_image(self):
        for widget in self.image_frame.winfo_children():
            widget.destroy()

        if isinstance(self.image, np.ndarray) and self.image.size > 0:
            image = Image.fromarray(self.image)
        elif isinstance(self.image, str) and self.image:
            image = Image.open(self.image)
        else:
            print("No image to display")
            return

        my_image = customtkinter.CTkImage(image, size=(800, 500))
        image_label = customtkinter.CTkLabel(self.image_frame, text="", image=my_image)
        image_label.pack(pady=10)

    def load_photo(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.png;*.jpg;*.jpeg")])
        if file_path:
            self.image = file_path
            self.original_img = file_path
            self.show_image()

    def reset_photo(self):
        self.image=self.original_img
        self.show_image()

    def save_photo(self):
        if not hasattr(self, 'image') or self.image is None:
            print("No image loaded.")
            return

        # Handle both path (str) and array/PIL Image
        if isinstance(self.image, str) and len(self.image) > 0:
            pil_image = Image.open(self.image)
        elif isinstance(self.image, np.ndarray) and self.image.size > 0:
            pil_image = Image.fromarray(np.uint8(self.image))  # Assumes [0,255] range [web:21][web:30]
        elif hasattr(self.image, 'size') and self.image.size[0] > 0:  # PIL Image
            pil_image = self.image
        else:
            print("Invalid or empty image data.")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Files", "*.png"), ("JPEG Files", "*.jpg"), ("All Files", "*.*")]
        )
        if file_path:
            try:
                # Upscale as before (optional)
                upscale_factor = 2.0
                new_size = (int(pil_image.width * upscale_factor), int(pil_image.height * upscale_factor))
                upscaled = pil_image.resize(new_size, Image.LANCZOS)

                upscaled.save(file_path)
                print(f"Image saved to {file_path}.")
            except Exception as e:
                print("Error saving:", e)

    def SwinIR_Process(self):
        image_path = self.image
        print(image_path)

        if not hasattr(self, 'wf') or not hasattr(self, 'swinir'):
            self.wf = Workflow()
            self.swinir = self.wf.add_task(name="infer_swinir_super_resolution", auto_connect=True)

        self.image = SwinIR_Process(image_path, self.wf, self.swinir)
        self.show_image()

    def Show_Blur(self):
        for widget in self.bottom_frame.winfo_children():
            widget.destroy()

        frame_height = self.bottom_frame.winfo_height()
        button_height = 30
        num_buttons = 3
        total_buttons_height = button_height * num_buttons
        padding_y = (frame_height - total_buttons_height) // 2

        gaussian_blur_button = customtkinter.CTkButton(self.bottom_frame, text="Gaussian Blur",command=self.GausrianBlur)
        gaussian_blur_button.pack(side=LEFT, padx=10, pady=(padding_y, 100))

        # radial_blur_button = customtkinter.CTkButton(self.bottom_frame, text="Radial Blur", command=self.Radial_Blur)
        # radial_blur_button.pack(side=LEFT, padx=10, pady=(padding_y, 100))

        directional_blur_button = customtkinter.CTkButton(self.bottom_frame, text="Directional Blur",command=self.Directional_Blur)
        directional_blur_button.pack(side=LEFT, padx=10, pady=(padding_y, 100))

        directional_blur_button = customtkinter.CTkButton(self.bottom_frame, text="Motion Blur",command=self.Motion_Blur)
        directional_blur_button.pack(side=LEFT, padx=10, pady=(padding_y, 100))

    def GausrianBlur(self):
        new_img=Blurs.GaussianBlur(self.original_img)
        # new_img = Blurs.gaussian_filter(self.original_img)
        if new_img:
            self.image=new_img
            self.show_image()

    def Radial_Blur(self):
        new_img=Blurs.RadialBlur(self.original_img)
        if new_img:
            self.image=new_img
            self.show_image()

    def Directional_Blur(self):
        angle=45
        new_img=Blurs.DirectionalBlur(self.original_img,angle)
        if new_img:
            self.image=new_img
            self.show_image()

    def Motion_Blur(self):
        new_img=Blurs.MotionBlur(self.original_img)
        if new_img:
            self.image=new_img
            self.show_image()

    def Polarizare_Imagine(self):
        new_img = Blurs.PolarizareImagine(self.image)
        if new_img:
            self.image = new_img
            self.show_image()

    def Turn_Black_White(self):
        # new_img=Blurs.convert_to_grayscale(self.image)
        new_img=GrayScale.convert_image_to_grayscale(self.image)
        if new_img:
            self.image = new_img
            self.show_image()

    def My_Filters(self):
        my_filters=MyDatabase.retrieve_my_filters(self.username)
        if my_filters:
            for widget in self.bottom_frame.winfo_children():
                widget.destroy()
            for filter in my_filters:
                filter_name = filter["filter_name"]
                filter_button = customtkinter.CTkButton(self.bottom_frame, text=filter_name,
                                                        command=lambda: self.apply_filter(filter), width=100,height=100)
                filter_button.grid(row=0, column=len(self.bottom_frame.grid_slaves()), padx=10, pady=50)

    def apply_filter(self,filter):
        new_img=Blurs.apply_my_filter(self.image,filter["red_intensity"],filter["green_intensity"],filter["blue_intensity"])
        if new_img:
            self.image=new_img
            self.show_image()
    def Create_Filter_Window(self):
        popupWindow = customtkinter.CTkToplevel(root)
        popupWindow.title("Create Filter")
        popupWindow.geometry("600x400")
        popupWindow.resizable(False, False)

        self.filter_name = customtkinter.CTkLabel(popupWindow, text="Filter Name:")
        self.filter_name.pack(fill=customtkinter.BOTH, padx=20, pady=5)

        self.filter_entry = customtkinter.CTkEntry(popupWindow)
        self.filter_entry.pack(fill=customtkinter.BOTH, padx=100, pady=5)

        self.red_label = customtkinter.CTkLabel(popupWindow, text="Red Intensity:")
        self.red_label.pack(fill=customtkinter.BOTH, padx=20, pady=5)
        self.red_slider = customtkinter.CTkSlider(popupWindow,from_=0, to=100)
        self.red_slider.pack(fill=customtkinter.BOTH, padx=100, pady=5)

        self.green_label = customtkinter.CTkLabel(popupWindow, text="Green Intensity:")
        self.green_label.pack(fill=customtkinter.BOTH, padx=20, pady=5)
        self.green_slider = customtkinter.CTkSlider(popupWindow, from_=0, to=100)
        self.green_slider.pack(fill=customtkinter.BOTH, padx=100, pady=5)

        self.blue_label = customtkinter.CTkLabel(popupWindow, text="Blue Intensity:")
        self.blue_label.pack(fill=customtkinter.BOTH, padx=20, pady=5)
        self.blue_slider = customtkinter.CTkSlider(popupWindow, from_=0, to=100)
        self.blue_slider.pack(fill=customtkinter.BOTH, padx=100, pady=5)

        self.create_filter = customtkinter.CTkButton(popupWindow,text="Create", command=self.save_filter)
        self.create_filter.pack(side=BOTTOM,pady=40)

    def save_filter(self):
        filter_name = self.filter_entry.get()

        red_intensity = self.red_slider.get()
        green_intensity = self.green_slider.get()
        blue_intensity = self.blue_slider.get()

        insert_id, message = MyDatabase.insert_filter(self.username, filter_name, red_intensity, green_intensity,
                                                      blue_intensity)

        if insert_id is None:
            CTkMessagebox(title="Error",
                          message="A filter with the same name already exists",
                          icon="cancel",
                          option_1="Ok")
        else:
            CTkMessagebox(title="Created",
                          icon="check",
                          message="Filter Created!")

    def enhance_image(self):
        model_path = "simple_cnn_model.pth"
        image_path = self.image
        self.image = enhance_image(model_path, image_path)
        # self.show_image()
        self.SwinIR_Process()

customtkinter.set_appearance_mode("dark")
customtkinter.set_default_color_theme("blue")

root = customtkinter.CTk()
App(root)
root.mainloop()
