import os
import random
from io import BytesIO
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw
import numpy as np
from multiprocessing import Pool, cpu_count
import time


def add_gaussian_noise(img, scale=25):
    arr = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, scale, arr.shape)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def add_salt_pepper_noise(img, density=0.02):
    arr = np.array(img)
    noisy = arr.copy()
    total_pixels = arr.size
    num_noise = int(total_pixels * density)
    coords = [np.random.randint(0, i - 1, num_noise) for i in arr.shape]
    noisy[tuple(coords)] = np.random.choice([0, 255], num_noise)
    return Image.fromarray(noisy)


def add_pixelation(img, block_size=16):
    small = img.resize((img.width // block_size, img.height // block_size), Image.BILINEAR)
    return small.resize(img.size, Image.NEAREST)


def add_jpeg_compression(img, quality=60):
    buffer = BytesIO()
    img.save(buffer, format='JPEG', quality=quality, optimize=True)
    buffer.seek(0)
    compressed = Image.open(buffer)
    buffer.close()
    return compressed


def add_speckle_noise(img):
    arr = np.array(img, dtype=np.float32)
    noise = np.random.gamma(1.0, 0.05, arr.shape)
    speckled = np.clip(arr * noise, 0, 255).astype(np.uint8)
    return Image.fromarray(speckled)


def add_motion_blur(img):
    direction = random.choice(['horizontal', 'vertical'])
    strength = random.randint(2, 5)
    for _ in range(strength):
        if direction == 'horizontal':
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.8, 1.8)))
        else:
            img = img.filter(ImageFilter.BoxBlur(radius=random.randint(1, 3)))
    return img


def add_scratches(img):
    scratch_img = Image.new('RGB', img.size, (0, 0, 0))
    draw = ImageDraw.Draw(scratch_img)

    for _ in range(random.randint(3, 10)):
        x1, y1 = random.randint(0, img.width), random.randint(0, img.height)
        x2, y2 = random.randint(0, img.width), random.randint(0, img.height)
        draw.line([(x1, y1), (x2, y2)], fill=(200, 200, 200), width=random.randint(1, 2))

    for _ in range(random.randint(5, 15)):
        x, y = random.randint(0, img.width), random.randint(0, img.height)
        draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(150, 150, 150))

    return Image.blend(img, scratch_img, alpha=random.uniform(0.1, 0.3))


def apply_low_quality_degradation(image_path):
    img = Image.open(image_path).convert('RGB')

    degradations = [
        lambda i: i.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 2.0))),
        lambda i: i.filter(ImageFilter.MedianFilter(size=random.randint(3, 7))),
        lambda i: add_gaussian_noise(i, scale=random.uniform(15, 40)),
        lambda i: add_salt_pepper_noise(i, density=random.uniform(0.01, 0.05)),
        lambda i: add_pixelation(i, block_size=random.randint(8, 24)),
        lambda i: add_jpeg_compression(i, quality=random.randint(40, 75)),
        lambda i: add_speckle_noise(i),
        lambda i: add_motion_blur(i),
        lambda i: add_scratches(i),
    ]

    num_degradations = random.randint(3, 5)
    chosen = random.sample(degradations, num_degradations)
    for deg in chosen:
        img = deg(img)

    return img


def process_single_image(args):
    input_path, output_path = args
    try:
        degraded_img = apply_low_quality_degradation(input_path)
        degraded_img.save(output_path, quality=85)
        return f' {os.path.basename(output_path)}'
    except Exception as e:
        return f'{os.path.basename(output_path)}: {str(e)}'


def batch_process_images(input_folder, output_folder, num_workers=None):
    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)

    os.makedirs(output_folder, exist_ok=True)

    image_files = [f for f in os.listdir(input_folder)
                   if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    if not image_files:
        print("No images found in input folder.")
        return

    tasks = [
        (os.path.join(input_folder, filename),
         os.path.join(output_folder, f"damaged_{filename}"))
        for filename in image_files
    ]

    print(f"Processing {len(image_files)} images with {num_workers} parallel processing")
    start_time = time.time()

    with Pool(processes=num_workers) as pool:
        results = pool.map(process_single_image, tasks)


    for result in results:
        print(result)

    elapsed = time.time() - start_time
    print(f"\n Processed {len(image_files)} images")


# Main execution
if __name__ == '__main__':
    input_folder = './input_data'
    output_folder = './damaged_images'

    batch_process_images(input_folder, output_folder, num_workers=None)
