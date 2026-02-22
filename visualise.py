import numpy as np
import matplotlib.pyplot as plt
import sys
import os

def infer_params(filename):
    """Infer grid size and dtype from filename."""
    base = os.path.basename(filename)
    dtype = np.float32 if "-float-" in base else np.float64
    parts = base.replace(".bin", "").split("-")
    n = 1000
    for p in parts:
        if p.isdigit():
            n = int(p)
            break
    return n, dtype

def visualize_grid(filename="grid.bin", n=None, dtype=None):
    """Read binary grid file and display as image."""
    if n is None or dtype is None:
        inferred_n, inferred_dtype = infer_params(filename)
        n = n if n is not None else inferred_n
        dtype = dtype if dtype is not None else inferred_dtype
    data = np.fromfile(filename, dtype=dtype)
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