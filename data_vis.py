import argparse
import io
import os
import struct
from functools import partial

import gradio as gr
import numpy as np
from PIL import Image


class IndexedDataset:
    def __init__(self, data_path):
        super(IndexedDataset, self).__init__()
        self.data_path = data_path
        self.index_file = os.path.join(data_path, "index.bin")
        self.data_file = os.path.join(data_path, "data.bin")
        self.index = self._load_index()
        self.data_handler = None
        self._build_reverse_index()

    def _build_reverse_index(self):
        """Build a reverse index for faster lookup."""
        print(f"build index for {os.path.basename(self.data_path)}")
        print('building char level reverse index...')
        self.c2s_index = {}
        for i in range(len(self.index)):
            _, label_str = self[i]
            for c in label_str:
                if c not in self.c2s_index:
                    self.c2s_index[c] = []
                self.c2s_index[c].append(i)

        print('building char level reverse index done')

    def _load_index(self):
        """Load the index file into memory."""
        index = []
        if os.path.exists(self.index_file):
            with open(self.index_file, "rb") as f:
                while True:
                    data = f.read(32)
                    if not data:
                        break

                    index.append(struct.unpack("QQQQ", data))

        return np.asarray(index, dtype=np.uint64)

    def __len__(self):
        return len(self.index)

    def __del__(self):
        if self.data_handler:
            self.data_handler.close()

    def read_data(self):
        self.data_handler = open(self.data_file, 'rb', buffering=0)

    def __getitem__(self, idx):
        if not self.data_handler:
            self.read_data()

        if idx >= len(self.index):
            raise IndexError("Index out of range")

        image_offset, image_size, label_offset, label_size = self.index[idx]
        # Read image bytes
        self.data_handler.seek(image_offset)
        img_bytes = self.data_handler.read(image_size)

        # Read label string
        self.data_handler.seek(label_offset)
        label_bytes = self.data_handler.read(label_size)
        label_str = label_bytes.decode('utf-8')

        return img_bytes, label_str


def show_samples(start_index, num_samples):
    global g_dataset
    if g_dataset is None:
        return ["请先加载数据集"] + [None] * (2 * len(sample_displays))

    dataset = g_dataset
    # 检查输入是否有效
    if start_index < 0 or start_index >= len(dataset):
        return ["Invalid start index"] + [None] * (2 * len(sample_displays))

    if num_samples <= 0 or start_index + num_samples > len(dataset):
        return ["Invalid number of samples"] + [None] * (2 * len(sample_displays))

    # 获取样本
    results = ["显示成功"]
    for i in range(len(sample_displays)):
        if i < num_samples:
            try:
                image_bytes, label = dataset[start_index + i]
                image = Image.open(io.BytesIO(image_bytes))
                results.extend([image, str(label)])
            except Exception as e:
                results.extend([None, f"Error: {str(e)}"])
        else:
            results.extend([None, None])

    return results


g_dataset_map = {}

# 创建 Gradio 界面
with gr.Blocks() as demo:
    gr.Markdown("# 数据集可视化")
    gr.Markdown("输入起始索引和样本数量查看多个图像和标签")

    default_dataset_path = "./output_dir/cn_160w_doc_narrow_style/final"
    default_dataset_status = "100M数据集加载和建索引约需1分钟"
    with gr.Row():
        with gr.Column():
            start_index = gr.Number(label="起始索引", value=0, precision=0)
            num_samples = gr.Number(label="样本数量", value=10, precision=0)
            dataset_path = gr.Textbox(label="数据集路径", value=default_dataset_path, interactive=True)
            dataset_status = gr.Textbox(label="数据集状态", value=default_dataset_status, interactive=False)

        with gr.Column():
            vis_status = gr.Textbox(label="显示状态", value="未显示", interactive=False)
            char_textbox = gr.Textbox(label="字符", value="", interactive=True)
            char_status = gr.Textbox(label="字符状态", value="", interactive=True)

            # 加载数据集
            load_data_btn = gr.Button("加载数据集")
            clean_data_btn = gr.Button("清理数据集")

            submit_btn = gr.Button("显示样本")
            random_submit_btn = gr.Button("随机显示样本")
            char_submit_btn = gr.Button("字符样本随机显示")

    def load_data(dataset_path):
        global g_dataset_map
        if dataset_path not in g_dataset_map:
            g_dataset_map[dataset_path] = IndexedDataset(dataset_path)

        return "数据集加载成功"

    def clean_data(dataset_path):
        global g_dataset_map
        if dataset_path in g_dataset_map:
            del g_dataset_map[dataset_path]

        return "数据集清理成功"

    load_data_btn.click(load_data, inputs=[dataset_path], outputs=[dataset_status])
    clean_data_btn.click(clean_data, inputs=[dataset_path], outputs=[dataset_status])

    with gr.Column():
        samples_output = gr.State()  # 用于存储样本数据
        # 创建固定数量的显示组件
        max_samples = 10  # 最大显示样本数
        sample_displays = []
        for i in range(max_samples):
            with gr.Row():
                image_display = gr.Image(visible=True, label="")
                label_display = gr.Textbox(visible=True, label="")
                sample_displays.extend([image_display, label_display])

            gr.Markdown("---")  # 添加分割线

    def show_samples(dataset_path, start_index, num_samples, enable_random=False):
        global g_dataset_map
        n_elements = 2 * num_samples
        if g_dataset_map is None:
            return ["请先加载数据集"] + [None] * n_elements

        dataset = g_dataset_map[dataset_path]
        # 检查输入是否有效
        if start_index < 0 or start_index >= len(dataset):
            return ["Invalid start index"] + [None] * n_elements

        if num_samples <= 0 or start_index + num_samples > len(dataset):
            return ["Invalid number of samples"] + [None] * n_elements

        if enable_random:
            start_index = np.random.randint(0, len(dataset) - num_samples)

        # 获取样本
        results = ["显示成功"]
        for i in range(num_samples):
            try:
                image_bytes, label = dataset[start_index + i]
                image = Image.open(io.BytesIO(image_bytes))
                results.extend([image, str(label)])
            except Exception as e:
                results.extend([None, f"Error: {str(e)}"])

        return results

    def show_char_samples(dataset_path, char, num_samples, enable_random=False):
        global g_dataset_map
        n_elements = 2 * num_samples
        if dataset_path not in g_dataset_map:
            return ["请先加载数据集"] + [None] * n_elements

        dataset = g_dataset_map[dataset_path]

        if '&' in char:
            all_char_indexes = []
            for c in char.split('&'):
                char_indexes = set(dataset.c2s_index.get(c, []))
                all_char_indexes.append(char_indexes)
            # 多个集合取交集
            char_indexes = list(set.intersection(*all_char_indexes))
        else:
            char_indexes = dataset.c2s_index.get(char, [])

        n = len(char_indexes)
        if n == 0:
            return ["字符不存在"] + [None] * n_elements

        freq = n / len(dataset) * 100
        dataset_name = os.path.basename(dataset_path)
        status_text = f"字符状态: n :{n}, freq:{freq:.02f}%, N:{len(dataset)}, 数据集:{dataset_name}"

        pic_num_samples = min(num_samples, n)
        indexes = np.random.choice(char_indexes, size=pic_num_samples, replace=False)
        # 获取样本
        results = [status_text]
        for i in range(pic_num_samples):
            try:
                image_bytes, label = dataset[indexes[i]]
                image = Image.open(io.BytesIO(image_bytes))
                results.extend([image, str(label)])
            except Exception as e:
                results.extend([None, f"Error: {str(e)}"])

        return results

    # 字符样本显示
    char_submit_btn.click(
        show_char_samples,
        inputs=[dataset_path, char_textbox, num_samples],
        outputs=[char_status] + sample_displays,
        api_name="show_char_samples",  # 添加api_name以明确接口
    )

    # 处理提交
    submit_btn.click(
        show_samples,
        inputs=[dataset_path, start_index, num_samples],
        outputs=[vis_status] + sample_displays,
        api_name="show_samples",  # 添加api_name以明确接口
    )

    random_show_samples_func = partial(show_samples, enable_random=True)
    random_submit_btn.click(
        random_show_samples_func,
        inputs=[dataset_path, start_index, num_samples],
        outputs=[vis_status] + sample_displays,
        api_name="random_show_samples",  # 添加api_name以明确接口
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=9123, help="Port to run the server on")
    parser.add_argument("--share", action="store_true", help="Create a public share link")
    args = parser.parse_args()

    # 启动服务
    demo.launch(server_name='0.0.0.0', server_port=args.port, share=args.share)
