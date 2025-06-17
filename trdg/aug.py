from PIL import Image
from io import BytesIO

def change_image_quality_return_pil(image: Image.Image, quality=50) -> Image.Image:
    """
    Simulate changing image quality and return a new PIL Image object.

    Args:
        image (PIL.Image): The input image.
        quality (int): JPEG quality (1-95).

    Returns:
        PIL.Image: Compressed and reloaded image as new PIL object.
    """
    # Convert to RGB if needed (JPEG doesn't support alpha or palette)
    if image.mode != "RGB":
        image = image.convert("RGB")

    buffer = BytesIO()
    image.save(buffer, format='JPEG', quality=quality, optimize=True)
    buffer.seek(0)

    compressed_image = Image.open(buffer)
    return compressed_image
