import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import tempfile

def gaussian_kernel(size, sigma=1):
    k = size // 2
    x = np.linspace(-k, k, size)
    y = np.linspace(-k, k, size)
    x, y = np.meshgrid(x, y)
    kernel = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    kernel = kernel / (2 * np.pi * sigma ** 2)
    return kernel / kernel.sum()

def apply_filter_chunk(padded_image, kernel, chunk_height, start_row):
    k_height, k_width = kernel.shape
    pad_height = k_height // 2
    pad_width = k_width//2
    img_height, img_width, channels = padded_image.shape

    filtered_chunk = np.zeros((chunk_height, img_width - 2 * pad_width, channels))

    for i in range(chunk_height):
        for j in range(img_width - 2 * pad_width):
            region = padded_image[start_row + i:start_row + i + k_height, j:j + k_width, :]
            filtered_chunk[i, j, :] = np.sum(region * kernel[:, :, np.newaxis], axis=(0, 1))

    return filtered_chunk

def gaussian_filter(image_path, kernel_size=15, sigma=5.0, num_threads=8):
    image = Image.open(image_path)
    image_np = np.array(image)

    gaussian_k = gaussian_kernel(kernel_size, sigma)

    img_height, img_width, channels = image_np.shape
    pad_height = kernel_size // 2
    pad_width = kernel_size // 2
    padded_image = np.pad(image_np, ((pad_height, pad_height), (pad_width, pad_width), (0, 0)), mode='constant')

    chunk_height = img_height // num_threads
    chunks = [(padded_image, gaussian_k, chunk_height if i < num_threads - 1 else img_height - chunk_height * (num_threads - 1), i * chunk_height) for i in range(num_threads)]

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        results = executor.map(lambda p: apply_filter_chunk(*p), chunks)

    filtered_image_np = np.vstack(list(results))

    filtered_image = Image.fromarray(np.uint8(filtered_image_np))
    temp_file = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    filtered_image.save(temp_file.name)
    filtered_image.show()
    temp_file.close()

    return temp_file.name

# Load an image using Pillow
image_path = './input_dataset/set1/0001000/0000001.png'

gaussian_filter(image_path)
