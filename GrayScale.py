import numpy as np
from PIL import Image

def rgb_to_grayscale(image_np):
    # Using the luminance formula
    grayscale = 0.2989 * image_np[:, :, 0] + 0.5870 * image_np[:, :, 1] + 0.1140 * image_np[:, :, 2]
    return grayscale

def convert_image_to_grayscale(image_path):

    image = Image.open(image_path)
    image_np = np.array(image)

    grayscale_image_np = rgb_to_grayscale(image_np)
    grayscale_image = Image.fromarray(np.uint8(grayscale_image_np))
    output_path = 'grayscale_image.jpg'
    grayscale_image.save(output_path)

    return output_path

