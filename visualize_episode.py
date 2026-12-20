"""Визуализация демо-эпизода из .npz (Урок 3).

Запуск:
    python3 visualize_episode.py
    python3 visualize_episode.py --path dataset/demo/episode_0000.npz
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Визуализация эпизода .npz")
    parser.add_argument(
        "--path", type=str, default="dataset/demo/episode_0000.npz",
        help="Путь к файлу эпизода .npz",
    )
    parser.add_argument(
        "--output", type=str, default="episode_frames.png",
        help="Путь для сохранения изображения",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    data = np.load(args.path)
    images = data["obs"]       # (T, 84, 84, 3)
    actions = data["actions"]  # (T, 8)
    print(f"Images shape: {images.shape}, Actions shape: {actions.shape}")

    steps = [0, 10, 20, 30]
    fig, axes = plt.subplots(1, len(steps), figsize=(15, 5))
    for i, step in enumerate(steps):
        if step < len(images):
            axes[i].imshow(images[step])
            axes[i].set_title(f"Step {step}")
            vec = np.array2string(actions[step], precision=2, suppress_small=True)
            print(f"Step {step:>3}: action = {vec}")
        axes[i].axis("off")
    plt.savefig(args.output)


if __name__ == "__main__":
    main()
