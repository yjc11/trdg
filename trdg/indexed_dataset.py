import mmap
import os
import struct


class IndexedDataset:
    def __init__(self, data_path, use_mmap=False):
        self.index_file = os.path.join(data_path, "index.bin")
        self.data_file = os.path.join(data_path, "data.bin")
        self.index = []
        self._load_index()
        if not use_mmap:
            self.data_handler = open(self.data_file, 'rb', buffering=0)
        else:
            with open(self.data_file, 'rb') as f:
                self.data_handler = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    def _load_index(self):
        """Load the index file into memory."""
        if os.path.exists(self.index_file):
            with open(self.index_file, "rb") as f:
                while True:
                    data = f.read(32)
                    if not data:
                        break

                    self.index.append(struct.unpack("QQQQ", data))

    def __len__(self):
        return len(self.index)

    def __del__(self):
        if self.data_handler:
            self.data_handler.close()

    def __getitem__(self, idx):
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


class IndexedDatasetBuilder(object):
    def __init__(self, data_path):
        if not os.path.exists(data_path):
            os.mkdir(data_path)

        self.index_file = os.path.join(data_path, "index.bin")

        self.data_file = os.path.join(data_path, "data.bin")

    def initialize(self, mode='w'):
        if mode == 'w':
            self.data_handler = open(self.data_file, 'wb')
            self.index_handler = open(self.index_file, 'wb')
        elif mode == 'a':
            self.data_handler = open(self.data_file, 'ab')
            self.index_handler = open(self.index_file, 'ab')

    def add_item(self, features):
        """Save images (bytes) and labels (string) to disk and create the index."""
        for img_bytes, label_bytes in features:
            # Save image bytes
            img_offset = self.data_handler.tell()
            img_size = len(img_bytes)
            self.data_handler.write(img_bytes)

            # Save label string as bytes
            label_offset = self.data_handler.tell()
            label_size = len(label_bytes)
            self.data_handler.write(label_bytes)

            # Write index (image_offset, image_size, label_offset, label_size)
            self.index_handler.write(struct.pack("QQQQ", img_offset, img_size, label_offset, label_size))

    def finalize(self):
        self.data_handler.close()
        self.index_handler.close()
