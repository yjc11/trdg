import argparse
import json
import os
import random
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import BytesIO
from itertools import chain
from pathlib import Path
from typing import Dict, List, Optional, Set

from PIL import ImageFile

from trdg.label_utils.label_replace import replaceFullToHalf

ImageFile.LOAD_TRUNCATED_IMAGES = True
from tqdm import tqdm

from trdg.config import AttrDict, Config
from trdg.font_generator import FontGenerator
from trdg.font_utils import get_font_chars
from trdg.generators import (
    GeneratorFromRandom,
    GeneratorFromStrings,
    GeneratorFromWikipedia,
)
from trdg.indexed_dataset import IndexedDataset, IndexedDatasetBuilder


class TextStyleManager:
    """Manages and provides text styles for different themes."""

    STYLES = {
        "classic": {
            "text_color": ["#111111", "#333333", "#2C3E50"],  # 深黑、柔和黑、墨蓝
            "stroke_fill": ["#FFFFFF", "#F8F8F8"],  # 白色描边，浅灰背景
        },
        "educational": {
            "text_color": ["#000000", "#222222"],  # 黑色系，清晰可读
            "stroke_fill": ["#CCCCCC", "#F0F0F0"],  # 灰色描边，极浅灰背景
        },
        "children": {
            "text_color": ["#FF6F61", "#FFA07A"],  # 西柚红、亮橘
            "stroke_fill": ["#FFFFFF", "#FFF8DC"],  # 白色描边，奶油底色
        },
        "literary": {
            "text_color": ["#4B3621", "#5C4033"],  # 深咖、棕褐色，复古感
            "stroke_fill": ["#F5F5DC", "#FFFFF0"],  # 米白、象牙白背景
        },
        "modern": {
            "text_color": ["#00BFFF", "#1E90FF"],  # 亮蓝、深蓝（科技风）
            "stroke_fill": ["#000000", "#1A1A1A"],  # 黑描边，深灰背景
        },
        "newsprint": {
            "text_color": ["#1A1A1A", "#2E2E2E"],
            "stroke_fill": ["#FFFFFF", "#FAF9F6"],  # 类似于旧报纸的灰白
        },
        "minimal": {
            "text_color": ["#111111", "#4D4D4D"],
            "stroke_fill": ["#FFFFFF", "#FFFFFF"],  # 无装饰风格
        },
        "darkmode": {
            "text_color": ["#EEEEEE", "#CCCCCC", "#FFFFFF", "#DDDDDD", "#F5EBD9", "#FAF0E6", "#FBFBFB", "#FAF9F6"],
            "stroke_fill": ["#000000", "#1C1C1C", "#66CCFF"],
        },
        "bule_background": {
            "text_color": ["#EEEEEE", "#FFFFFF", "#DDDDDD", "#F5EBD9", "#FAF0E6", "#FBFBFB", "#FAF9F6", "#c0eeff"],
            "stroke_fill": ["#000000", "#1C1C1C", "#66CCFF"],
        },
        "grey_background": {
            "text_color": ["#f6f8f7",  "#EEEEEE", "#FFFFFF", "#FBFBFB", "#FAF9F6", '#fcfcfc'],
            "stroke_fill": ["#000000", "#1C1C1C", "#66CCFF"],
        },
        "vintage": {
            "text_color": ["#3E2F1C", "#5A4A3F"],  # 棕调
            "stroke_fill": ["#F5EBD9", "#FAF0E6"],  # 仿羊皮纸背景
        },
        "notebook": {
            "text_color": ["#202124", "#5F6368"],  # Google 风格字体颜色
            "stroke_fill": ["#FFFFFF", "#FBFBFB"],
        },
    }

    @classmethod
    def get_style(cls, theme: str) -> dict:
        """Returns a random style for the given theme."""
        if theme not in cls.STYLES:
            raise ValueError(f"Theme '{theme}' is not available. Choose from {list(cls.STYLES.keys())}.")
        style = cls.STYLES[theme]
        return {
            "text_color": random.choice(style["text_color"]),
            "stroke_fill": random.choice(style["stroke_fill"]),
        }

    @classmethod
    def list_themes(cls) -> list:
        """Returns a list of available themes."""
        return list(cls.STYLES.keys())


def parse_text_file(file_path: str, delimiter: Optional[str]) -> list:
    """Parses the text file and filters non-English characters."""
    texts = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if delimiter:
                name, text = line.split(delimiter, 1)
            else:
                text = line
            if text.strip():
                text = text.strip()
                texts.append(text)
    random.shuffle(texts)
    return texts


def split_chunks(data: list, num_chunks: int) -> List[list]:
    """Split a list into N nearly equal chunks."""
    chunk_size = len(data) // num_chunks
    chunks = []
    for i in range(num_chunks):
        start = i * chunk_size
        end = None if i + 1 == num_chunks else (i + 1) * chunk_size
        chunk_dict = data[start:end]
        chunks.append(chunk_dict)
    return chunks


def save_tags(tags: list, output_dir: str, exclude_tags: list):
    """Saves the generated tags to a JSONL file."""
    tags = list(chain.from_iterable(tags))
    output_file = os.path.join(output_dir, "tags.jsonl")
    with open(output_file, 'w', encoding='utf-8') as f:
        for tag in tags:
            tag = {k: v for k, v in tag.items() if k not in exclude_tags}
            f.write(json.dumps(tag, ensure_ascii=False) + '\n')
    print(f"Tags saved to {output_file}")


def generate_tags(
    texts: list,
    config_path: str,
    output_dir: str,
    process_id: int,
    random_seed: Optional[int] = None,
    replace_full_to_half: bool = False,
):
    """Worker process to generate images and save indexed dataset."""
    random.seed(process_id * random_seed if random_seed is not None else process_id)
    temp_output_dir = os.path.join(output_dir, f"temp_{process_id}")
    Path(temp_output_dir).mkdir(parents=True, exist_ok=True)
    config = Config(config_path)
    font_params = config.Font
    render_params = config.Render
    bg_param = config.Background

    font_generator = FontGenerator(font_params)
    style_manager = TextStyleManager()

    tags = []
    for text in tqdm(texts, desc=f"Process {process_id} generating tags"):
        text = ' '.join(text.split())
        # fonts_obj, fonts_size, fonts_index = font_generator.get_font([text])
        try:
            fonts_obj, fonts_size, fonts_index = font_generator.get_font([text])
        except Exception as e:
            print(f"Error generating font for text '{text}': {e}")
            continue

        style_choose_mode = render_params.text_color.style.mode
        style_list = render_params.text_color.style.get('list', [])
        exclude_style = render_params.text_color.style.get('exclude_style', [])
        if style_choose_mode == 'any':
            style = random.choice([i for i in style_manager.list_themes() if i not in exclude_style])
        elif style_choose_mode == 'from_list':
            style = random.choice([i for i in style_list if i not in exclude_style])
        else:
            raise NotImplementedError
        tags.append(
            {
                "text": text,
                'replace_full_to_half': '' if not replace_full_to_half else replaceFullToHalf(text),
                "fonts": [font_generator.fontnames[i] for i in fonts_index],
                'font_info': {
                    "fonts_idx": fonts_index,
                    "sizes": fonts_size,
                },
                "size": fonts_size[0],
                "background_type": random.choice(render_params.background.types),
                "stroke_width": random.randint(
                    render_params.text_color.stroke_width_range[0],
                    render_params.text_color.stroke_width_range[1],
                ),
                'random_blur': render_params.blur.random_blur,
                "style_name": style,
                "style": style_manager.get_style(style),
                "blur": random.choice(render_params.blur.value_list),
                'fit': random.random() < render_params.fit_prob,
                "margins": (
                    render_params.margins.top,
                    render_params.margins.left,
                    render_params.margins.bottom,
                    render_params.margins.right,
                ),
                "word_split": render_params.get("word_split", False),
                "character_spacing": render_params.get("character_spacing", 0),
            }
        )
    return tags


def generate_images(tags: list, output_dir: str, process_id: int, font_params, seed: Optional[int] = None):
    """Worker process to generate images and save indexed dataset."""
    random.seed(process_id * seed if seed is not None else process_id)
    temp_output_dir = os.path.join(output_dir, f"temp_{process_id}")
    Path(temp_output_dir).mkdir(parents=True, exist_ok=True)

    font_generator = FontGenerator(font_params)
    builder = IndexedDatasetBuilder(temp_output_dir)
    builder.initialize(mode='w')

    for tag in tqdm(tags, desc=f"Process {process_id} generating images"):
        style = tag["style"]
        text = tag["text"]
        font_names = tag["fonts"]
        font_info = tag["font_info"]
        fonts_size = font_info['sizes']
        fonts_idx = font_info['fonts_idx']
        font_info['fonts'] = [font_generator.size_font_dict[size][idx] for size, idx in zip(fonts_size, fonts_idx)]

        generator = GeneratorFromStrings(
            [text],
            fonts=[font_names],
            margins=tag["margins"],
            size=tag["size"],
            word_split=tag['word_split'],
            character_spacing=tag['character_spacing'],
            count=1,
            blur=tag["blur"],
            text_color=style["text_color"],
            stroke_fill=style["stroke_fill"],
            stroke_width=tag["stroke_width"],
            random_blur=bool(tag["random_blur"]),
            fit=bool(tag['fit']),
            background_type=tag["background_type"],
            font_info=font_info,
            # distorsion_type=random.choice([3]),
        )
        try:
            img, lbl = next(generator)
        except Exception as e:
            print(f"Error generating image for text '{text}' with font '{font_names}': {e}")
            continue
        if img is None:
            continue
        try:
            lbl = replaceFullToHalf(text) if tag.get('replace_full_to_half') else text
            img_buffer = BytesIO()
            img.save(img_buffer, format='JPEG')
            img_bytes = img_buffer.getvalue()
            builder.add_item([(img_bytes, lbl.encode('utf-8'))])
        except Exception as e:
            print(f"Error saving image for text '{text}' with font '{font_names}': {e}")
            continue
    builder.finalize()


def merge_datasets(temp_dirs: List[str], final_output_dir: str):
    """Merge multiple indexed datasets into one."""
    final_builder = IndexedDatasetBuilder(final_output_dir)
    final_builder.initialize(mode='w')

    for temp_dir in temp_dirs:
        ds = IndexedDataset(temp_dir, use_mmap=False)
        for i in range(len(ds)):
            img_bytes, label = ds[i]
            final_builder.add_item([(img_bytes, label.encode('utf-8'))])
    final_builder.finalize()


def main():
    argparser = argparse.ArgumentParser(description="Generate images with text using specified fonts.")
    argparser.add_argument(
        "-c",
        "--config",
        type=str,
        default="./configs/basic.yaml",
        help="Path to the configuration file.",
    )
    args = argparser.parse_args()

    config = Config(args.config)
    num_processes = config.Global.num_processes
    output_dir = config.Global.output_dir
    font_params = config.Font
    render_param = config.Render
    random_seed = config.Global.random_seed
    max_samples = config.Global.get("max_samples")

    texts = parse_text_file(config.Corpus.text_file, config.Corpus.delimiter)
    if max_samples:
        texts = texts[:max_samples]
    chunks = split_chunks(texts, num_processes)
    # font2charset = load_fonts(FONT_DIRS)
    # print(f"Valid font {len(font2charset)}")

    temp_dirs = [os.path.join(output_dir, f'temp_{i}') for i in range(num_processes)]
    if num_processes > 1:
        tags = []
        with ProcessPoolExecutor(max_workers=num_processes) as executor:
            futures = [
                executor.submit(
                    generate_tags,
                    texts=chunks[i],
                    config_path=args.config,
                    output_dir=output_dir,
                    process_id=i,
                    random_seed=random_seed,
                    replace_full_to_half=config.Corpus.full_to_half,
                )
                for i in range(num_processes)
            ]
            for future in as_completed(futures):
                tags.append(future.result())
                print(future.exception())

        save_tags(tags, output_dir, exclude_tags=["font_info"])

        with ProcessPoolExecutor(max_workers=num_processes) as executor:
            futures = [
                executor.submit(generate_images, tags[i], output_dir, i, font_params) for i in range(num_processes)
            ]
            for future in tqdm(as_completed(futures), desc="Generating images"):
                future.result()
                future.exception()  # Raise any exceptions that occurred in the worker processes

    else:
        tags = []
        for i in range(num_processes):
            tags.append(
                generate_tags(
                    texts=chunks[i],
                    config_path=args.config,
                    output_dir=output_dir,
                    process_id=i,
                    random_seed=random_seed,
                    replace_full_to_half=config.Corpus.full_to_half,
                )
            )
        save_tags(tags, output_dir, exclude_tags=["font_info"])

        for i in range(num_processes):
            generate_images(tags[i], output_dir, i, font_params)
    print(f"Generated {len(temp_dirs)} temporary datasets.")

    final_output_dir = os.path.join(output_dir, "final")
    Path(final_output_dir).mkdir(parents=True, exist_ok=True)
    merge_datasets(temp_dirs, final_output_dir)

    # Optional: clean up temp dirs
    if not config.Global.keep_middle_files:
        for d in temp_dirs:
            shutil.rmtree(d, ignore_errors=True)

    print(f"All processes finished. Merged dataset saved in {final_output_dir}.")


if __name__ == '__main__':
    main()
