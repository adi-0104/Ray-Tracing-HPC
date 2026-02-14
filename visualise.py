import numpy as np
import matplotlib.pyplot as plt
import sys

def visualize_grid(filename="grid.bin", n=1000):
    """Read binary grid file and display as image."""
    data = np.fromfile(filename, dtype=np.float64)
    grid = data.reshape((n, n))

    print(f"Grid shape: {grid.shape}")
    print(f"Min: {grid.min():.6f}, Max: {grid.max():.6f}")
    print(f"Non-zero cells: {np.count_nonzero(grid)}")

    plt.figure(figsize=(8, 8))
    plt.imshow(grid, cmap='gray', origin='lower')
    plt.colorbar(label='Brightness')
    plt.title('Ray Traced Sphere')
    plt.xlabel('j (W_Z axis)')
    plt.ylabel('i (W_X axis)')
    outname = filename.replace('.bin', '.png')
    plt.savefig(outname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved to {outname}")

if __name__ == "__main__":
    fname = sys.argv[1] if len(sys.argv) > 1 else "grid.bin"
    visualize_grid(fname)