import math
import os
import random
import random as rnd

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def gaussian_noise(height: int, width: int) -> Image:
    """
    Create a background with Gaussian noise (to mimic paper)
    """

    # We create an all white image
    image = np.ones((height, width)) * 255

    # We add gaussian noise
    cv2.randn(image, 235, 10)

    return Image.fromarray(image).convert("RGBA")


def plain_white(height: int, width: int) -> Image:
    """
    Create a plain white background
    """

    return Image.new("L", (width, height), 255).convert("RGBA")


def quasicrystal(height: int, width: int) -> Image:
    """
    Create a background with quasicrystal (https://en.wikipedia.org/wiki/Quasicrystal)
    """

    image = Image.new("L", (width, height))
    pixels = image.load()

    frequency = rnd.random() * 30 + 20  # frequency
    phase = rnd.random() * 2 * math.pi  # phase
    rotation_count = rnd.randint(10, 20)  # of rotations

    for kw in range(width):
        y = float(kw) / (width - 1) * 4 * math.pi - 2 * math.pi
        for kh in range(height):
            x = float(kh) / (height - 1) * 4 * math.pi - 2 * math.pi
            z = 0.0
            for i in range(rotation_count):
                r = math.hypot(x, y)
                a = math.atan2(y, x) + i * math.pi * 2.0 / rotation_count
                z += math.cos(r * math.sin(a) * frequency + phase)
            c = int(255 - round(255 * z / rotation_count))
            pixels[kw, kh] = c  # grayscale
    return image.convert("RGBA")


def image(height: int, width: int, image_dir: str) -> Image:
    """
    Create a background with a image
    """
    images = os.listdir(image_dir)

    if len(images) > 0:
        pic = Image.open(os.path.join(image_dir, images[rnd.randint(0, len(images) - 1)]))

        if pic.size[0] < width:
            pic = pic.resize(
                [width, int(pic.size[1] * (width / pic.size[0]))],
                Image.Resampling.LANCZOS,
            )
        if pic.size[1] < height:
            pic = pic.resize(
                [int(pic.size[0] * (height / pic.size[1])), height],
                Image.Resampling.LANCZOS,
            )

        if pic.size[0] == width:
            x = 0
        else:
            x = rnd.randint(0, pic.size[0] - width)
        if pic.size[1] == height:
            y = 0
        else:
            y = rnd.randint(0, pic.size[1] - height)

        return pic.crop((x, y, x + width, y + height))
    else:
        raise Exception("No images where found in the images folder!")


def adjust_brightness(rgba_img: Image, factor: float) -> Image.Image:
    """
    调整图像亮度。

    参数:
    - factor (float): 亮度因子
        - 1.0 表示原始亮度
        - <1.0 表示变暗（如 0.5 是一半亮度）
        - >1.0 表示变亮（如 1.5 是增强亮度）

    返回:
    - Image.Image: 调整后的图像对象
    """
    enhancer = ImageEnhance.Brightness(rgba_img)
    return enhancer.enhance(factor)


def gray_background(width: int, height: int) -> Image.Image:
    """
    创建一个常用灰色背景的图像，用于文档或书籍的背景。

    参数:
    - width (int): 图像的宽度
    - height (int): 图像的高度
    - gray_level (int): 灰度级别，0(黑色) 到 255(白色)，推荐范围220-245用于纸张背景

    返回:
    - Image.Image: 灰色背景的图像对象
    """
    # 限制灰度级别在有效范围
    colors = ['#6f7170', '#6b6c6e', '#6e6f71', '#636363', '#636466', '#7a7c7b', '#494a49', '#555756']
    random_color = random.choice(colors)
    img = Image.new("RGB", (width, height), random_color).convert("RGBA")
    b_factor = random.uniform(0.5, 1.5)
    img = adjust_brightness(img, b_factor)

    return img


def blue_background(name: str, height: int, width: int) -> Image:
    """
    Create a plain blue background by color name
    Supported names: 'alice_blue', 'light_sky_blue', 'powder_blue',
                     'steel_blue', 'slate_blue', 'cadet_blue',
                     'dodger_blue', 'midnight_blue'
    """

    colors = [
        '#1E90FF',
        '#6d92b8',
        '#205892',
        '#3a6b9f',
        '#1c4e81',
        '#194470',
        '#153a60',
        '#537eab',
        '#6087af',
        '#4976a3',
        '#336598',
        '#1c548c',
        '#194c7e',
    ]
    random_color = random.choice(colors)

    img = Image.new("RGB", (width, height), random_color).convert("RGBA")
    b_factor = random.uniform(0.5, 1.0)
    img = adjust_brightness(img, b_factor)

    return img


class DarkBackgroundGenerator:
    def __init__(self, width=600, height=900):
        self.width = width
        self.height = height
        self.background_types = [
            self.solid_color_bg,
            self.vertical_gradient_bg,
            self.noise_texture_bg,
            self.bokeh_blur_bg,
            self.diagonal_gradient_bg,
            self.dark_blue_mix_bg,
            self.deep_blue_glow_bg,
            self.dark_paper_texture_bg,
        ]

    # 1. 纯色背景
    def solid_color_bg(self):
        color = tuple(random.randint(0, 30) for _ in range(3))  # 深色
        img = Image.new("RGB", (self.width, self.height), color)
        return img

    # 2. 垂直渐变
    def vertical_gradient_bg(self):
        top_color = np.array([10, 10, 10])
        bottom_color = np.array([40, 40, 40])
        array = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        for y in range(self.height):
            ratio = y / self.height
            color = (1 - ratio) * top_color + ratio * bottom_color
            array[y, :] = color.astype(np.uint8)
        img = Image.fromarray(array)
        return img

    # 3. 噪点纹理
    def noise_texture_bg(self):
        array = np.random.randint(0, 50, (self.height, self.width), dtype=np.uint8)
        img = Image.fromarray(array, mode='L').convert("RGB")
        return img

    # 4. 模糊光斑 Bokeh 风格
    def bokeh_blur_bg(self):
        img = Image.new("RGB", (self.width, self.height), (15, 15, 20))
        draw = ImageDraw.Draw(img)
        for _ in range(50):
            x = random.randint(0, self.width)
            y = random.randint(0, self.height)
            r = random.randint(30, 100)
            color = (random.randint(60, 100),) * 3
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        img = img.filter(ImageFilter.GaussianBlur(radius=12))
        return img

    # 5. 柔和斜向渐变
    def diagonal_gradient_bg(self):
        base = Image.new("RGB", (self.width, self.height), (10, 10, 15))
        overlay = Image.new("RGB", (self.width, self.height), (40, 40, 60))
        mask = Image.linear_gradient("L").resize((self.width, self.height))
        img = Image.composite(overlay, base, mask)
        return img

    # 6. 黑蓝混合背景
    def dark_blue_mix_bg(self):
        img = Image.new("RGB", (self.width, self.height), (10, 10, 25))
        draw = ImageDraw.Draw(img)
        for _ in range(300):
            x = random.randint(0, self.width)
            y = random.randint(0, self.height)
            r = random.randint(1, 3)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(random.randint(20, 60), 20, 60))
        img = img.filter(ImageFilter.GaussianBlur(1))
        return img

    def deep_blue_glow_bg(self):
        base_color = (5, 10, 30)  # 深蓝底色
        img = Image.new("RGB", (self.width, self.height), base_color)
        draw = ImageDraw.Draw(img)
        # 叠加冷色光晕
        for _ in range(8):
            x = random.randint(-100, self.width + 100)
            y = random.randint(-100, self.height + 100)
            radius = random.randint(150, 300)
            glow = Image.new("RGB", (self.width, self.height), (0, 0, 0))
            glow_draw = ImageDraw.Draw(glow)
            blue_glow = (random.randint(40, 80), random.randint(80, 160), 255)
            glow_draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=blue_glow)
            glow = glow.filter(ImageFilter.GaussianBlur(radius=60))
            img = Image.blend(img, glow, alpha=0.2)
        return img

    def dark_paper_texture_bg(self):
        # 基础深色调
        base = Image.new("RGB", (self.width, self.height), (20, 20, 20))
        draw = ImageDraw.Draw(base)
        # 添加纸纹模拟（纵横细线）
        for i in range(0, self.width, 4):
            draw.line([(i, 0), (i, self.height)], fill=(25, 25, 25), width=1)
        for j in range(0, self.height, 4):
            draw.line([(0, j), (self.width, j)], fill=(25, 25, 25), width=1)
        # 添加光斑
        glow = Image.new("RGB", (self.width, self.height), (0, 0, 0))
        glow_draw = ImageDraw.Draw(glow)
        for _ in range(5):
            x, y = random.randint(0, self.width), random.randint(0, self.height)
            r = random.randint(80, 200)
            color = (random.randint(60, 90), random.randint(60, 90), random.randint(60, 120))
            glow_draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        glow = glow.filter(ImageFilter.GaussianBlur(50))
        result = Image.blend(base, glow, alpha=0.2)
        return result
