import os
import tempfile
from PIL import Image
import numpy as np




def convolve2d(image, kernel, padding='same'):
    if image.ndim == 3:
        result = np.zeros_like(image)
        for c in range(image.shape[2]):
            result[:, :, c] = convolve2d(image[:, :, c], kernel, padding)
        return result

    img = image.astype(np.float32)
    k_height, k_width = kernel.shape
    img_height, img_width = img.shape

    pad_h = k_height // 2
    pad_w = k_width // 2
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')

    output = np.zeros_like(img)

    # Convolution
    for i in range(img_height):
        for j in range(img_width):
            region = padded[i:i + k_height, j:j + k_width]
            output[i, j] = np.sum(region * kernel)

    return np.clip(output, 0, 255).astype(np.uint8)


def gaussian_kernel_1d(size, sigma=1.0):
    x = np.arange(size) - (size - 1) / 2.0
    kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def gaussian_kernel_2d(size, sigma=1.0):
    k1d = gaussian_kernel_1d(size, sigma)
    k2d = np.outer(k1d, k1d)
    return k2d / k2d.sum()



def GaussianBlur(image_path, sigma=1.0, kernel_size=5):
    try:
        image = Image.open(image_path).convert('RGB')
        img_array = np.array(image)

        kernel = gaussian_kernel_2d(kernel_size, sigma)
        blurred = convolve2d(img_array, kernel)

        result_img = Image.fromarray(np.uint8(blurred))
        temp_file = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        result_img.save(temp_file.name)
        temp_file.close()
        return temp_file.name
    except Exception as e:
        print("Error in GaussianBlur:", e)
        return None


def DirectionalBlur(image_path, kernel_size=15):
    try:
        image = Image.open(image_path).convert('RGB')
        img_array = np.array(image)

        # Horizontal motion kernel
        kernel_h = np.zeros((1, kernel_size))
        kernel_h[0, :] = 1.0 / kernel_size

        blurred = convolve2d(img_array, kernel_h)

        result_img = Image.fromarray(np.uint8(blurred))
        temp_file = tempfile.NamedTemporaryFile(suffix="_horizontal.jpg", delete=False)
        result_img.save(temp_file.name)
        return temp_file.name
    except Exception as e:
        print("Error in DirectionalBlur:", e)
        return None


def MotionBlur(image_path, kernel_size=15):
    try:
        image = Image.open(image_path).convert('RGB')
        img_array = np.array(image)

        # Vertical motion kernel
        kernel_v = np.zeros((kernel_size, 1))
        kernel_v[:, 0] = 1.0 / kernel_size

        blurred = convolve2d(img_array, kernel_v)

        result_img = Image.fromarray(np.uint8(blurred))
        temp_file = tempfile.NamedTemporaryFile(suffix="_vertical.jpg", delete=False)
        result_img.save(temp_file.name)
        return temp_file.name
    except Exception as e:
        print("Error in MotionBlur:", e)
        return None


def PolarizareImagine(image_path):
    try:
        image = Image.open(image_path).convert('L')  # Grayscale
        img_array = np.array(image)

        # threshold at 127
        binary = np.where(img_array > 127, 255, 0).astype(np.uint8)

        result_img = Image.fromarray(binary, mode='L')
        temp_file = tempfile.NamedTemporaryFile(suffix="_polarized.jpg", delete=False)
        result_img.save(temp_file.name)
        return temp_file.name
    except Exception as e:
        print("Error in PolarizareImagine:", e)
        return None


def convert_to_grayscale(image_path):
    try:
        image = Image.open(image_path).convert('RGB')
        img_array = np.array(image)

        gray = np.dot(img_array[..., :3], [0.299, 0.587, 0.114])

        result_img = Image.fromarray(np.uint8(gray), mode='L')
        temp_file = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        result_img.save(temp_file.name)
        temp_file.close()
        return temp_file.name
    except Exception as e:
        print("Error in convert_to_grayscale:", e)
        return None




def sobel_edge_detection(image_path):
    try:
        image = Image.open(image_path).convert('L')
        img_array = np.array(image, dtype=np.float32)

        # Sobel kernels
        Gx = np.array([[-1, 0, 1],
                       [-2, 0, 2],
                       [-1, 0, 1]], dtype=np.float32)

        Gy = np.array([[-1, -2, -1],
                       [0, 0, 0],
                       [1, 2, 1]], dtype=np.float32)

        # Padding
        padded = np.pad(img_array, 1, mode='constant')
        height, width = img_array.shape

        # Compute gradients
        gx = np.zeros_like(img_array)
        gy = np.zeros_like(img_array)

        for i in range(height):
            for j in range(width):
                region = padded[i:i + 3, j:j + 3]
                gx[i, j] = np.sum(Gx * region)
                gy[i, j] = np.sum(Gy * region)

        magnitude = np.sqrt(gx ** 2 + gy ** 2)
        magnitude = (magnitude / magnitude.max() * 255).astype(np.uint8)

        result_img = Image.fromarray(magnitude, mode='L')
        temp_file = tempfile.NamedTemporaryFile(suffix="_edges.jpg", delete=False)
        result_img.save(temp_file.name)
        return temp_file.name
    except Exception as e:
        print("Error in sobel_edge_detection:", e)
        return None


def laplacian_edge_detection(image_path):
    try:
        image = Image.open(image_path).convert('L')
        img_array = np.array(image, dtype=np.float32)

        # Laplacian kernel
        laplacian_kernel = np.array([[0, -1, 0],
                                     [-1, 4, -1],
                                     [0, -1, 0]], dtype=np.float32)

        edges = convolve2d(img_array, laplacian_kernel)

        result_img = Image.fromarray(np.uint8(edges))
        temp_file = tempfile.NamedTemporaryFile(suffix="_laplacian.jpg", delete=False)
        result_img.save(temp_file.name)
        return temp_file.name
    except Exception as e:
        print("Error in laplacian_edge_detection:", e)
        return None


def sharpen_filter(image_path):
    try:
        image = Image.open(image_path).convert('RGB')
        img_array = np.array(image)

        sharpen_kernel = np.array([[0, -1, 0],
                                   [-1, 5, -1],
                                   [0, -1, 0]], dtype=np.float32)

        sharpened = convolve2d(img_array, sharpen_kernel)

        result_img = Image.fromarray(np.uint8(np.clip(sharpened, 0, 255)))
        temp_file = tempfile.NamedTemporaryFile(suffix="_sharpened.jpg", delete=False)
        result_img.save(temp_file.name)
        return temp_file.name
    except Exception as e:
        print("Error in sharpen_filter:", e)
        return None
