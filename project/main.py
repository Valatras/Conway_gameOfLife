# main.py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from gpu_compute import step_gpu

def make_random_grid(width, height, prob=0.12):
    # random 0/1 uint32
    return (np.random.rand(height, width) < prob).astype(np.uint32)

def main():
    width, height = 256, 256   # modifie la taille si tu veux
    grid = make_random_grid(width, height, prob=0.12)

    fig, ax = plt.subplots()
    im = ax.imshow(grid, cmap="gray_r", vmin=0, vmax=1)
    ax.set_title("Conway's Game of Life (GPU)")
    ax.axis('off')

    def update(frame):
        nonlocal grid
        grid = step_gpu(grid)
        im.set_data(grid)
        return [im]

    ani = animation.FuncAnimation(fig, update, interval=50, blit=True)
    plt.show()

if __name__ == "__main__":
    main()
