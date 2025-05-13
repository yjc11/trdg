import hashlib
import io
import json
import os
import shutil
import unicodedata
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


def encode_image_to_bytes(image, format="PNG"):
    # 创建字节流对象
    img_byte_arr = io.BytesIO()
    # 将图像保存到字节流中
    image.save(img_byte_arr, format=format)
    # 获取字节数据
    return img_byte_arr.getvalue()


def gen_char_image_hash(canvas, c, font):
    img0 = canvas.copy()
    img0 = Image.fromarray(img0)
    draw = ImageDraw.Draw(img0)
    try:
        if c:
            draw.text((5, 5), c, font=font, fill=(0, 0, 0))
        img_bytes = encode_image_to_bytes(img0)
        return hashlib.md5(img_bytes).hexdigest()
    except Exception as e:
        return None


def get_font_paths(font_dir):
    font_paths = []
    for root, dirs, files in os.walk(font_dir):
        for file in files:
            file_name = file.lower()
            if file_name.endswith('.ttf') or file_name.endswith('.ttc') or file_name.endswith('.otf'):
                fontname = os.path.join(root, file)
                font_paths.append(fontname)

    return font_paths


def get_font_hash(font_path):
    return hashlib.md5(open(font_path, 'rb').read()).hexdigest()


def get_font_properties(font_path):
    # 不准确
    font = TTFont(font_path)

    # 获取字体名称
    name_table = font['name']
    if name_table.getName(1, 3, 1, 1033):
        font_name = name_table.getName(1, 3, 1, 1033).toUnicode()
    else:
        font_name = "Unknown"

    # 获取字体的 PANOSE 信息
    os2_table = font['OS/2']
    panose = os2_table.panose

    # PANOSE 的 bFamilyType 和 bProportion
    family_type = panose.bFamilyType  # 字体系列类型
    proportion = panose.bProportion  # 字体比例类型
    serif_style = panose.bSerifStyle  # 字体风格

    # 判断字体类型
    if family_type == 2:  # 2 表示拉丁文本字体
        if serif_style in [2, 11]:  # 2: 无衬线, 11: 无衬线现代
            font_type = "sans-serif"
        elif serif_style in [3, 4, 5, 6, 7, 8, 9, 10]:  # 3-10: 衬线
            font_type = "serif"
        elif serif_style == 1:  # 1: 等宽
            font_type = "mono"
        else:
            font_type = "unknown"
    else:
        font_type = "unknown"

    if family_type == 0:
        # 检查是否为等宽字体
        if hasattr(os2_table, 'isFixedPitch') and os2_table.isFixedPitch:
            font_type = "mono"
    # # 判断字体粗细
    weight = os2_table.usWeightClass
    is_bold = weight >= 700  # 700 及以上表示粗体

    # 判断字体是否为斜体
    is_italic = font['post'].italicAngle != 0

    return {
        "name0": os.path.basename(font_path),
        "name": font_name,
        "type": font_type,
        "family_type": family_type,
        "proportion": proportion,
        "serif_style": serif_style,
        "bold": is_bold,
        "italic": is_italic,
    }


def is_control_char(char):
    return unicodedata.category(char) == 'Cc'


def get_font_chars(font_path):
    # Check if it's a collection
    try:
        font = TTFont(font_path)
    except Exception as e:
        font = TTFont(font_path, fontNumber=0)

    charset = set()
    cmap = font.getBestCmap()
    for code in cmap.keys():
        if is_control_char(chr(code)):
            continue

        charset.add(chr(code))

    font.close()
    charset = sorted(charset)
    return charset


def calc_font_hit_rate(charset, cand_texts):
    hit_counts = 0
    for c in cand_texts:
        if c in charset:
            hit_counts += 1
    return hit_counts / len(cand_texts)


def filter_fonts(font_dir, filter_font_file, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    filter_fonts = open(filter_font_file).readlines()
    filter_fonts = [t.strip() for t in filter_fonts if t.strip()]

    font_paths = get_font_paths(font_dir)
    for font_path in font_paths:
        font_name = os.path.basename(font_path)
        if font_name in filter_fonts:
            shutil.copy(font_path, os.path.join(output_dir, font_name))


def _get_font_vis_charset(font_path, charsets):
    canvas = np.ones((64, 64, 3), 'uint8') * 255
    empty_image_md5 = gen_char_image_hash(canvas, '', None)

    font_tag = os.path.basename(font_path)
    md5_counter = Counter()
    c_md5_map = {}
    font = ImageFont.truetype(font_path, 20, 0)

    for c in charsets:
        md5_sign = gen_char_image_hash(canvas, c, font)
        if md5_sign is not None and md5_sign != empty_image_md5:
            c_md5_map[md5_sign] = c
            md5_counter[md5_sign] += 1

    chars = []
    for md5_sign, count in md5_counter.items():
        if count == 1:
            chars.append(c_md5_map[md5_sign])

    font_hash = get_font_hash(font_path)
    result = {
        'font_name': font_tag,
        'font_hash': font_hash,
        'char_cnt': len(chars),
        'chars': sorted(chars),
    }
    return result


def get_font_charsets_v3(font_dir, output_file, filter_font_file=None):
    if filter_font_file is not None:
        filter_font_names = open(filter_font_file).readlines()
        filter_font_names = [t.strip() for t in filter_font_names if t.strip()]
    else:
        filter_font_names = []

    font_paths = get_font_paths(font_dir)
    font_hash_map = {}
    filtered_font_paths = []
    for font_path in font_paths:
        font_name = os.path.basename(font_path)
        if font_name in filter_font_names:
            continue

        font_hash = get_font_hash(font_path)
        if font_hash in font_hash_map:
            continue
        else:
            font_hash_map[font_hash] = font_path
            filtered_font_paths.append(font_path)

    results = []
    error_fonts = []
    for font_path in tqdm(filtered_font_paths):
        font_name = os.path.basename(font_path)
        charset = get_font_chars(font_path)
        try:
            vis_result = _get_font_vis_charset(font_path, charset)
            results.append(vis_result)
        except Exception as e:
            print(e)
            error_fonts.append(font_name)

    print('error fonts num: ', len(error_fonts), error_fonts)
    with open(output_file, 'w') as fout:
        for result in results:
            fout.write(json.dumps(result, ensure_ascii=False) + '\n')


def get_fanti_fonts_name(fanti_charset_file, output_file):
    infos = []
    with open(fanti_charset_file) as fin:
        for line in fin:
            if line.strip():
                info = json.loads(line)
                infos.append(info)

    with open(output_file, 'w') as fout:
        for info in infos:
            fout.write(info['font_name'] + '\n')


def merge_fonts(font_input_dir, font_output_dir):
    font_names = os.listdir(font_output_dir)
    font_names = [t.strip() for t in font_names if t.strip().endswith('f')]

    font_hash_map = {}
    for font_name in font_names:
        font_path = os.path.join(font_output_dir, font_name)
        font_hash = get_font_hash(font_path)
        font_hash_map[font_hash] = font_name

    font_paths = get_font_paths(font_input_dir)

    # only keep one type of font
    # depublicate fonts by [NAME].ttf [NAME].ttc [NAME].otf
    fonts_name_map = {}
    filter_fonts_paths = []
    for font_path in font_paths:
        font_name = os.path.basename(font_path)
        font_name = font_name.split('.')[0]
        if font_name in fonts_name_map:
            continue
        else:
            filter_fonts_paths.append(font_path)
            fonts_name_map[font_name] = True

    print('total fonts num: ', len(font_paths))
    print('filter fonts num: ', len(filter_fonts_paths))
    font_paths = filter_fonts_paths

    for font_path in tqdm(font_paths):
        font_name = os.path.basename(font_path)
        if font_name in font_hash_map:
            continue
        else:
            font_hash = get_font_hash(font_path)
            font_hash_map[font_hash] = font_name
        try:
            if os.path.isfile(font_path):
                shutil.copy(font_path, os.path.join(font_output_dir, font_name))
        except Exception as e:
            print('Error', e, font_name)


if __name__ == "__main__":
    # fonts_dir = '/workspace/datasets/fonts/fonts_collection_v0/'
    font_dir = '/Users/youjiachen/Desktop/Projects/2025/TextRecognitionDataGenerator/trdg/fonts/latin'
    output_dir = './filter.json'
    get_font_charsets_v3(font_dir=font_dir, output_file=output_dir)

    # filter_fonts(
    #     '/workspace/datasets/fonts/fonts_collection_v1',
    #     './yuliao/fonts/fanti_fonts.txt',
    #     './output/twfont_v0',
    # )

    # filter_fonts(
    #     '/home/public/fonts_src/cache/',
    #     './yuliao/fonts/fanti_fonts_ori.txt',
    #     './output/twfont_ori',
    # )

    # merge_fonts(
    #     '/home/hanfeng/Downloads/TWFonts/',
    #     '/home/hanfeng/Datasets/twfont_v1/',
    # )

    # merge_fonts(
    #     '/home/hanfeng/Downloads/QZZ002（可商用字体合集新版）/',
    #     '/home/hanfeng/Datasets/twfont_v2/',
    # )

    # get_font_charsets_v3(
    #     '/home/hanfeng/Datasets/twfont_v1/',
    #     './output/twfont_v1_vis_charset.jsonl',
    # )

    # get_font_charsets_v3(
    #     '/home/hanfeng/Datasets/twfont_v2/',
    #     './output/twfont_v2_vis_charset.jsonl',
    # )

    # get_font_charsets_v3(
    #     './output/twfont_v0/',
    #     './output/twfont_v0_vis_charset.jsonl',
    # )

    # get_font_charsets_v3(
    #     './output/twfont_ori/',
    #     './output/twfont_ori_vis_charset.jsonl',
    # )

    # merge_fonts(
    #     './output/twfont_ori',
    #     './output/twfont_collections_v1',
    # )

    # merge_fonts(
    #     '/home/hanfeng/Datasets/twfont_v1/',
    #     './output/twfont_collections_v1',
    # )

    # merge_fonts(
    #     './output/twfont_v0',
    #     './output/twfont_collections_v1',
    # )
