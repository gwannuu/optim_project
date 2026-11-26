import os
import pickle
import tarfile
import urllib.request

import numpy as np

URL = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def _read_batch(path):
    with open(path, 'rb') as f:
        batch = pickle.load(f, encoding='bytes')
    images = batch[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images, np.array(batch[b'labels'], dtype=np.int32)


def load_cifar10(data_dir):
    """Return normalized (train_images, train_labels, test_images, test_labels), downloading if needed."""
    data_dir = os.path.expanduser(data_dir)
    root = os.path.join(data_dir, 'cifar-10-batches-py')
    if not os.path.exists(root):
        os.makedirs(data_dir, exist_ok=True)
        archive = os.path.join(data_dir, 'cifar-10-python.tar.gz')
        if not os.path.exists(archive):
            urllib.request.urlretrieve(URL, archive + '.part')
            os.replace(archive + '.part', archive)
        with tarfile.open(archive) as tar:
            tar.extractall(data_dir, filter='data')

    train = [_read_batch(os.path.join(root, f'data_batch_{i}')) for i in range(1, 6)]
    train_images = np.concatenate([images for images, _ in train])
    train_labels = np.concatenate([labels for _, labels in train])
    test_images, test_labels = _read_batch(os.path.join(root, 'test_batch'))

    def normalize(images):
        return (images.astype(np.float32) / 255.0 - MEAN) / STD

    return normalize(train_images), train_labels, normalize(test_images), test_labels
