import base64
import os
import pickle
import random
from collections import defaultdict
from functools import lru_cache
from io import BytesIO
from typing import Dict, List, Set, Tuple

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from trdg.utils import get_text_height, get_text_width


class FontGenerator(object):
    # Font Class manages the font meta information
    # and provides basic font generation methods
    def __init__(self, params):
        # parse the parameters
        self.parse_font_params(params)

        # filter fonts by tags and fontnames information
        self.filter_fonts()

        # [TODO] considering the compatibility of the old interface
        # improvement: tag_writer records the fontname and size.
        # image_writer requests the fontgenerator object to get the font type
        # then write the character using this truetype
        if self.use_old_interface:
            self.size_font_dict, self.charset_list = self.load_font()
            print('old font interface rebuilt')

    def parse_font_params(self, params):
        # parse the font-relative parameters
        self.root_dir = params['font_root_dir']
        self.databasename = params['font_database']
        self.font_choose_policy = params['font_choose_policy']  # normal, random, best_match, best_match_by_priority
        self.font_size_range = params['font_size_range']
        self.font_size_diff = params['font_size_diff']
        self.font_size_list = list(range(self.font_size_range[0], self.font_size_range[1]))
        self.h5_mode = params.get('h5_mode', 'r')
        self.exclude_tags = params.get('exclude_tags', [])
        self.require_tags = params.get('require_tags', [])
        self.require_fontnames = params.get('fontnames', [])
        self.exclude_fontnames = params.get('exclude_fontnames', [])
        self.fontnames = []
        self.F = h5py.File(os.path.join(self.root_dir, self.databasename), self.h5_mode)
        self.use_old_interface = params.get('old_font_interface', True)
        self.char2font_idx = defaultdict(set)
        self.priority_tag_list = params.get('priority_tag_list', [])
        self.priority_font_list = [[] for _ in range(len(self.priority_tag_list) + 1)]

        self.pid = params.get('pid', -1)
        if self.pid != -1:
            self.event = params['event']

        self.cachedir = params.get('cachedir', '/public/data-forge-resource/fonts_cache')
        if not os.path.exists(self.cachedir):
            os.makedirs(self.cachedir)
        return

    def filter_fonts(self):
        # filter the fontnames according to the requirements
        def is_keep(tag, exclude_tags, require_tags):
            # tag : dict, request tag
            # exclude_tags : list, if tag contains any element in exclude tags, return False
            # require_tags : list of list, e.g, [[a, b], [c], [d,e]], if tag should contain
            # (a or b) and (c) and (d or e) to return True
            # 2nd filter
            for exclude in exclude_tags:
                k, v = exclude.split('-', 1)
                if v in tag[k]:
                    return False
            # 3rd filter
            for require in require_tags:
                assert isinstance(require, list), print('require_tags format [[a,b,c],[d],[e,f]]')
                if len(require) == 0:
                    continue
                s = 0
                for rr in require:
                    k, v = rr.split('-', 1)
                    if v in tag[k]:
                        s += 1
                if s == 0:
                    return False
            return True

        # 1st filter by user specifed fontnames
        if len(self.require_fontnames) == 0:
            self.require_fontnames = self.get_database_fontnames()

        # 2nd filter by excluding the undesired tags
        # 3rd filter by requiring the desired tags
        for fontname in self.require_fontnames:
            if fontname in self.exclude_fontnames:
                continue
            this_tag = self.request_database_tags(fontname)

            if is_keep(this_tag, self.exclude_tags, self.require_tags):
                self.fontnames.append(fontname)
                font_idx = len(self.fontnames) - 1

                if self.font_choose_policy == 'best_match_by_priority':
                    font_assigned = False
                    for priority_idx, priority_tag in enumerate(self.priority_tag_list):
                        for tag in priority_tag:
                            k, v = tag.split('-', 1)
                            if v in this_tag[k]:
                                self.priority_font_list[priority_idx].append((font_idx, fontname))
                                font_assigned = True
                                break
                        if font_assigned:
                            break
                    # 如果没有匹配任何优先级组，放入最低优先级
                    if not font_assigned:
                        self.priority_font_list[-1].append((font_idx, fontname))

        # stat fontnames size
        self.font_num = self.get_fontsize()
        print('total font amount after filtering: %d' % self.font_num)
        if self.fontnames:
            assert self.font_num > 0, print('zero font after the filtration')
        return

    def load_font(self):
        # will be deprecated in the future version as the low efficiency and
        # high memory occupation are indeed fucking intolerable
        # size font dict and associated writable charset table
        def is_cache_valid():
            for fontname in self.fontnames:
                if not os.path.exists(os.path.join(self.cachedir, fontname)):
                    return False
            return True

        if self.pid in [-1, 0]:
            if not is_cache_valid():
                print('initialisation of font bytes in process 0')
                for fontname in tqdm(self.fontnames):
                    font_bytes = self.request_database_font(fontname)
                    fontpath = os.path.join(self.cachedir, fontname)
                    if not os.path.exists(fontpath):
                        with open(fontpath, 'wb') as f:
                            f.write(font_bytes)

            if self.pid == 0:
                self.event.set()
        else:
            self.event.wait()

        print('initialisation of font_size_dict')
        size_font_dict = {}
        charset_list = []
        for fs in tqdm(self.font_size_list, desc='font size'):
            ttf_list = []
            for fontname in self.fontnames:
                ttf_list.append(ImageFont.truetype(os.path.join(self.cachedir, fontname), fs, 0))
            size_font_dict[fs] = ttf_list

        for font_idx, fontname in enumerate(self.fontnames):
            charset_list.append(set(self.request_database_chars(fontname)))
            for char in charset_list[-1]:
                self.char2font_idx[char].add(font_idx)

        return size_font_dict, charset_list

    def get_font(self, texts):
        # given the texts, choose the font and fontsize for every character
        # texts : list of texts, e.g. ['I am', 'a fucking ', 'student']
        font_choose_policy = self.font_choose_policy
        # these options are applied in every part of the texts
        use_same_font = True
        use_same_font_size = True
        if font_choose_policy == "random_font_and_size" or font_choose_policy == "random":
            use_same_font = False
            use_same_font_size = False
        elif font_choose_policy == "random_font":
            use_same_font = False
        elif font_choose_policy == "random_font_size":
            use_same_font_size = False

        fonts = []
        fonts_size = []
        fonts_index = []

        base_font_size = np.random.choice(self.font_size_list)
        font_size_fn = lambda: np.random.randint(
            max(base_font_size - self.font_size_diff, self.font_size_range[0]),
            min(base_font_size + self.font_size_diff, self.font_size_range[1]),
        )
        for text in texts:
            if self.font_choose_policy == 'best_match':
                font_choice_seed = np.random.randint(0, 1000000)
                group_base_font_size = font_size_fn()
                font_sizes = [group_base_font_size] * len(text)
                fonts, fonts_size, fonts_index = self.find_best_match_font_group(text, font_sizes, font_choice_seed)
            elif self.font_choose_policy == 'best_match_by_priority':
                font_choice_seed = np.random.randint(0, 1000000)
                group_base_font_size = font_size_fn()
                font_sizes = [group_base_font_size] * len(text)
                fonts, fonts_size, fonts_index = self.find_font_group_by_priority(text, font_sizes, font_choice_seed)
            else:
                if use_same_font:
                    font_choice_seed = np.random.randint(0, 1000000)
                if use_same_font_size:
                    group_base_font_size = font_size_fn()
                    font_sizes = [group_base_font_size] * len(text)
                else:
                    font_sizes = [font_size_fn() for _ in range(len(text))]
                for i, char in enumerate(text):
                    if not use_same_font:
                        font_choice_seed = np.random.randint(0, 1000000)
                    if char != ' ':
                        font, font_size, font_idx = self._pick_font(font_sizes[i], char, font_choice_seed)
                        fonts.append(font)
                        fonts_size.append(font_size)
                        fonts_index.append(font_idx)
                    else:
                        fonts.append(fonts[-1])
                        fonts_size.append(fonts_size[-1])
                        fonts_index.append(fonts_index[-1])

        return fonts, fonts_size, fonts_index

    def add_font(self, ttf_path, chars, tags):
        # add new font to the database
        key = os.path.basename(ttf_path)
        with open(ttf_path, 'rb') as f:
            font_bytes = f.read()
        if self.databasename != '4pd_fonts_v0.h5':
            font_bytes = base64.b64encode(font_bytes)

        self.F[key + '/font'] = str(font_bytes)
        self.F[key + '/meta_info/chars'] = chars
        self.F[key + '/meta_info/tags'] = str(tags)
        print('%s added in the database' % key)
        return

    def del_font(self, fontname):
        # delete font
        if fontname not in list(self.F.keys()):
            print('%s not found in the database' % fontname)
        else:
            del self.F[fontname]
            print('%s deleted' % fontname)
        return

    def update_font(self, link, val):
        # update font information
        self.F[link][()] = val
        print('%s link updated' % link)
        return

    def request_database_font(self, fontname):
        # return font bytes given the fontname
        # [TODO] eval is slow. we might change it to encode
        font_bytes = eval(self.F[fontname + '/font'][()])
        if self.databasename != '4pd_fonts_v0.h5':
            font_bytes = base64.b64decode(font_bytes)
        return font_bytes

    @lru_cache(maxsize=None)
    def request_database_chars(self, fontname):
        # return the associated writable chars given the fontname
        chars = self.F[fontname + '/meta_info/chars'].asstr()[()]
        return chars

    def request_database_tags(self, fontname):
        # return the tag given the fontname
        tags = eval(self.F[fontname + '/meta_info/tags'][()])
        return tags

    def get_database_fontnames(self):
        # return all the available fontnames of the database
        # [warning] it is thus the fontnames **before** the filter process
        # if you want to get the filterred fontnames, use get_fontnames() instead
        return list(self.F.keys())

    def get_database_fontsize(self):
        # return the number of the font in the database
        return len(list(self.F.keys()))

    def get_fontnames(self):
        # the list of fontnames after filtering
        return self.fontnames

    def get_fontsize(self):
        # the size of fontnames after filtering
        return len(self.fontnames)

    # visualisation methods
    def vis_font(self, fontname, texts, savedir, pictname=None, row_max_chars=50, draw_title=True):
        # divide text into some parts according to the row_max_chars constraint
        if not os.path.exists(fontname):
            font_bytes = self.request_database_font(fontname)
            font = ImageFont.truetype(BytesIO(font_bytes), 20, 0)
        else:
            font = ImageFont.truetype(fontname, 20, 0)
        CANVAS = []

        def vis_local(text):
            N = len(text)
            parts = int(N / row_max_chars) + int(N % row_max_chars > 0)
            interval = int(N / parts)
            parts_text = []
            for i in range(parts):
                if i != parts - 1:
                    parts_text.append(text[i * interval : (i + 1) * interval])
                else:
                    parts_text.append(text[i * interval :])

            # determine canvas size
            w_max = 0
            h_max = 0
            for tt in parts_text:
                try:
                    bbox = font.getbbox(tt)
                    w = bbox[2] - bbox[0]
                    h = bbox[3] - bbox[1]
                except:
                    w, h = 0, 0
                w_max = max(w, w_max)
                h_max = max(h, h_max)
            w_max += 20
            h_max += 10
            canvas = np.ones((h_max, w_max, 3), 'uint8') * 255

            # draw
            CANVAS = []
            for tt in parts_text:
                img0 = canvas.copy()
                img0 = Image.fromarray(img0)
                draw = ImageDraw.Draw(img0)
                draw.text((5, 5), tt, font=font, fill=(0, 0, 0))
                CANVAS.append(np.array(img0))
            # concat and convert RGB to BGR
            img1 = np.concatenate(CANVAS, axis=0)[:, :, ::-1]
            return img1, img1.shape[0], img1.shape[1]

        w_max = 0
        h_max = 0
        for text in texts:
            img_tmp, h, w = vis_local(text)
            CANVAS.append(img_tmp)
            w_max = max(w_max, w)
            h_max = max(h_max, h)

        blank = np.ones((30, w_max, 3), 'uint8') * 255

        if draw_title:
            img0 = blank.copy()
            img0 = Image.fromarray(img0)
            draw = ImageDraw.Draw(img0)
            draw.text((int(w_max / 3), 5), fontname, font=font, fill=(0, 0, 0))
            CANVAS = [np.array(img0)] + CANVAS

        if not os.path.exists(savedir):
            os.makedirs(savedir)
        if pictname is None:
            if '/' in fontname:
                fontname = fontname.split('/')[-1]
            pictname = fontname + '.jpg'

        blank[13:17, :, :] = 0
        CANVAS_pad = []
        for tmp in CANVAS:
            w = tmp.shape[1]
            if w != w_max:
                tail = np.ones((tmp.shape[0], w_max - w, 3), 'uint8') * 255
                tmp = np.concatenate([tmp, tail], axis=1)
            CANVAS_pad.append(tmp)
            CANVAS_pad.append(blank)
        img1 = np.concatenate(CANVAS_pad[:-1], axis=0)
        cv2.imwrite(os.path.join(savedir, pictname), img1)
        return

    def write_text_to_background(self):
        # [TODO] currently this function is implemented in image_writer class
        # may be moved in FontGenerator class in the future version
        pass

    @staticmethod
    def check_font_valid(charset, text):
        for t in text:
            if t not in charset:
                return False
        return True

    def _pick_font(self, fs, char, seed):
        # 给定字体大小fs，返回该大小下的字体列表
        # 从字体列表中采样一个字体，检查该字体是否能够渲染给定字符
        # 如果可以，返回该字体；否则重新采样
        font_randomstate = np.random.RandomState(seed=seed)
        font_idx = font_randomstate.randint(0, self.font_num)
        i = 0
        while not self.check_font_valid(self.charset_list[font_idx], char):
            i += 1
            font_idx = font_randomstate.randint(0, self.font_num)
            if i >= 500:
                raise Exception(f"tried {self.font_num} times. no font found for text: {[char]}")
        return self.size_font_dict[fs][font_idx], fs, font_idx

    def find_best_match_font_group(self, text, font_sizes, seed):
        """
        为给定文本找到最佳匹配的字体组合

        Args:
            text (str): 需要渲染的文本
            font_size (int): 字体大小
            seed (int): 随机种子

        Returns:
            tuple: (fonts, fonts_size, fonts_index)
                - fonts: 每个字符对应的字体对象列表
                - fonts_size: 每个字符对应的字体大小列表
                - fonts_index: 每个字符对应的字体索引列表

        算法流程:
        1. 遍历所有字体的字符集，计算对文本的覆盖率，找到覆盖率最高的字体组
        2. 从覆盖率最高的字体组中随机选择一个作为主字体
        3. 对于主字体无法覆盖的字符，随机选择其他能够渲染该字符的字体
        """
        random.seed(seed)
        cover_count = np.zeros(self.font_num, dtype=int)
        for char in text:
            for font_idx in self.char2font_idx.get(char, set()):
                cover_count[font_idx] += 1
        best_cover = cover_count.max()
        main_font_idxs = np.where(cover_count == best_cover)[0]
        main_font_idx = np.random.choice(main_font_idxs)
        main_font_charset = self.charset_list[main_font_idx]

        fonts = []
        fonts_size = []
        fonts_index = []
        for char, f_size in zip(text, font_sizes):
            if char not in main_font_charset:
                if char == ' ':
                    font_obj = fonts[-1]
                    f_size = fonts_size[-1]
                    font_idx = fonts_index[-1]
                else:
                    font_obj, f_size, font_idx = self._pick_font(f_size, char, seed)
            else:
                font_obj = self.size_font_dict[f_size][main_font_idx]
                font_idx = main_font_idx
            fonts.append(font_obj)
            fonts_size.append(f_size)
            fonts_index.append(font_idx)

        return fonts, fonts_size, fonts_index

    def find_font_group_by_priority(self, text: str, font_sizes: List[int], seed: int):
        """
        为给定文本找到最佳匹配的字体组合

        Args:
            text (str): 需要渲染的文本
            font_sizes (List[int]): 每个字符对应的字体大小列表
            seed (int): 随机种子

        Returns:
            tuple: (fonts, fonts_size, fonts_index)
                - fonts: 每个字符对应的字体对象列表
                - fonts_size: 每个字符对应的字体大小列表
                - fonts_index: 每个字符对应的字体索引列表

        算法流程:
        1. 遍历优先级列表，选出第一优先级列表中最高匹配度的字体，并随机选出一个作为主字体
        2. 对于主字体无法覆盖的字符，根据优先级从高到低选出能够覆盖该字符的字体
        """
        random.seed(seed)
        np.random.seed(seed)

        # 找到主字体：从最高优先级开始，找到覆盖率最高的字体
        main_font_idx = None
        main_font_charset = None

        for priority_level in self.priority_font_list:
            if not priority_level:  # 跳过空的优先级
                continue

            # 计算当前优先级中每个字体的覆盖率
            best_cover = 0
            best_font_idxs = []

            for font_idx, fontname in priority_level:
                cover_count = 0
                font_charset = self.charset_list[font_idx]
                for char in text:
                    if char in font_charset:
                        cover_count += 1

                if cover_count > best_cover:
                    best_cover = cover_count
                    best_font_idxs = [font_idx]
                elif cover_count == best_cover:
                    best_font_idxs.append(font_idx)

            # 如果找到了能覆盖字符的字体，就选择这个优先级
            if best_cover > 0:
                main_font_idx = np.random.choice(best_font_idxs)
                main_font_charset = self.charset_list[main_font_idx]
                break

        # 如果没有找到主字体，fallback到所有字体中随机选择
        if main_font_idx is None:
            main_font_idx = np.random.randint(0, self.font_num)
            main_font_charset = self.charset_list[main_font_idx]

        # 为每个字符分配字体
        fonts = []
        fonts_size = []
        fonts_index = []

        for char, f_size in zip(text, font_sizes):
            if char in main_font_charset:
                # 主字体可以覆盖该字符
                font_obj = self.size_font_dict[f_size][main_font_idx]
                font_idx = main_font_idx
            elif char == ' ':
                # 空格使用前一个字符的字体
                font_obj = fonts[-1] if fonts else self.size_font_dict[f_size][main_font_idx]
                f_size = fonts_size[-1] if fonts_size else f_size
                font_idx = fonts_index[-1] if fonts_index else main_font_idx
            else:
                # 主字体无法覆盖，按优先级寻找能够覆盖的字体
                found_font = False
                for priority_level in self.priority_font_list:
                    if not priority_level:
                        continue

                    # 在当前优先级中找到能覆盖该字符的字体
                    candidate_font_idxs = []
                    for font_idx_candidate, fontname in priority_level:
                        if char in self.charset_list[font_idx_candidate]:
                            candidate_font_idxs.append(font_idx_candidate)

                    if candidate_font_idxs:
                        # 从候选字体中随机选择一个
                        font_idx = np.random.choice(candidate_font_idxs)
                        font_obj = self.size_font_dict[f_size][font_idx]
                        found_font = True
                        break

                # 如果优先级列表中都找不到，使用原有的_pick_font方法
                if not found_font:
                    font_obj, f_size, font_idx = self._pick_font(f_size, char, seed)

            fonts.append(font_obj)
            fonts_size.append(f_size)
            fonts_index.append(font_idx)

        return fonts, fonts_size, fonts_index
