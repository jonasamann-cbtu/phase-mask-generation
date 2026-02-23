import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Optional (fast interpolation). If not available, PIL fallback is used.
try:
    from scipy.ndimage import zoom
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

try:
    from PIL import Image
    _HAVE_PIL = True
except Exception:
    _HAVE_PIL = False


# -----------------------------
# User parameters
# -----------------------------
phase_mask_xlsx = "phase_profile_axicon29_f=300um_r=50um_532nm_pxsize=357nm.xlsx"

lam = 532e-9             # [m]
Lx = 150e-6              # simulation window [m]
Ly = 150e-6
#Nx = 3500
#Ny = 3500
Nx = 280*13
Ny = 280*13

flat_top_size_x = 100e-6 # [m]
flat_top_size_y = 100e-6 # [m]

mask_pitch = 357e-9      # [m] per mask pixel (given)
phase_units = "rad"      # "rad" | "cycles" | "deg"  (set correctly for your file)

z_min = 0.0
z_max = 100e-6           # [m]
dz = 1e-6                # [m] (increase if too slow, e.g. 2e-6 or 5e-6)


# -----------------------------
# Helpers
# -----------------------------
def load_phase_mask_excel(path: str, sheet_name=0) -> np.ndarray:
    """
    Reads a 2D numeric array from an Excel sheet.
    - Assumes the sheet contains only the phase array (no headers).
    - Drops rows/cols that are entirely NaN (common when sheet has padding).
    """
    df = pd.read_excel(path, sheet_name=sheet_name, header=None, engine="openpyxl")
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    arr = df.to_numpy(dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("Loaded phase mask is not 2D.")
    return arr

def convert_phase_units(phase: np.ndarray, units: str) -> np.ndarray:
    units = units.lower().strip()
    if units == "rad":
        return phase
    if units == "cycles":  # 1 cycle = 2pi rad
        return (2*np.pi * phase).astype(np.float32)
    if units == "deg":
        return (np.deg2rad(phase)).astype(np.float32)
    raise ValueError(f"Unknown phase_units='{units}'. Use 'rad', 'cycles', or 'deg'.")

def resize_phase_phasor(phase: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    """
    Resizes phase via resizing the complex phasor exp(i*phase) then taking angle.
    This avoids wrap artifacts.
    out_shape = (out_Ny, out_Nx)
    """
    out_Ny, out_Nx = out_shape
    ph = phase.astype(np.float32)
    phasor = np.exp(1j * ph).astype(np.complex64)
    re = np.real(phasor).astype(np.float32)
    im = np.imag(phasor).astype(np.float32)

    if _HAVE_SCIPY:
        zy = out_Ny / ph.shape[0]
        zx = out_Nx / ph.shape[1]
        re_r = zoom(re, (zy, zx), order=0).astype(np.float32)
        im_r = zoom(im, (zy, zx), order=0).astype(np.float32)
    else:
        if not _HAVE_PIL:
            raise RuntimeError("Need scipy or pillow for resizing.")
        def _pil_resize(a, w, h):
            img = Image.fromarray(a, mode="F")
            img2 = img.resize((w, h), resample=Image.NEAREST)
            return np.array(img2, dtype=np.float32)
        re_r = _pil_resize(re, out_Nx, out_Ny)
        im_r = _pil_resize(im, out_Nx, out_Ny)

    return np.angle(re_r + 1j*im_r).astype(np.float32)

def resize_phase_phasor_nearest(phase: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    """
    Nearest-neighbor / block-constant resampling:
    Jeder Output-Pixel kopiert genau einen Input-Pixel (keine Glättung).
    Phase wird über den Phasor exp(i*phase) gehandhabt (robust bei Wraps).
    """
    out_Ny, out_Nx = out_shape
    in_Ny, in_Nx = phase.shape

    phasor = np.exp(1j * phase).astype(np.complex64)

    # output index -> input index (piecewise constant mapping)
    y_idx = (np.floor(np.arange(out_Ny) * (in_Ny / out_Ny))).astype(np.int64)
    x_idx = (np.floor(np.arange(out_Nx) * (in_Nx / out_Nx))).astype(np.int64)

    y_idx = np.clip(y_idx, 0, in_Ny - 1)
    x_idx = np.clip(x_idx, 0, in_Nx - 1)

    phasor_r = phasor[np.ix_(y_idx, x_idx)]
    return np.angle(phasor_r).astype(np.float32)

def resize_phase_nearest_direct(phase: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    out_Ny, out_Nx = out_shape
    in_Ny, in_Nx = phase.shape

    y_idx = (np.floor(np.arange(out_Ny) * (in_Ny / out_Ny))).astype(np.int64)
    x_idx = (np.floor(np.arange(out_Nx) * (in_Nx / out_Nx))).astype(np.int64)

    y_idx = np.clip(y_idx, 0, in_Ny - 1)
    x_idx = np.clip(x_idx, 0, in_Nx - 1)

    return phase[np.ix_(y_idx, x_idx)].astype(np.float32)

def make_flat_top(X, Y, sx, sy) -> np.ndarray:
    return ((np.abs(X) <= sx/2) & (np.abs(Y) <= sy/2)).astype(np.float32)

def angular_spectrum_kz(Nx, Ny, dx, dy, k0) -> np.ndarray:
    fx = np.fft.fftfreq(Nx, d=dx)
    fy = np.fft.fftfreq(Ny, d=dy)
    kx = 2*np.pi*fx
    ky = 2*np.pi*fy
    KX, KY = np.meshgrid(kx, ky)  # (Ny, Nx)
    inside = (k0*k0 - (KX*KX + KY*KY)).astype(np.float32)

    kz = np.empty((Ny, Nx), dtype=np.complex64)
    pos = inside >= 0
    kz[pos] = np.sqrt(inside[pos]).astype(np.float32) + 0j
    kz[~pos] = 1j * np.sqrt((-inside[~pos]).astype(np.float32))
    return kz


# -----------------------------
# Grid
# -----------------------------
dx = Lx / Nx
dy = Ly / Ny
x = (np.arange(Nx) - Nx//2) * dx
y = (np.arange(Ny) - Ny//2) * dy
X, Y = np.meshgrid(x, y)  # (Ny, Nx)

k0 = 2*np.pi/lam

# Input amplitude
A_in = make_flat_top(X, Y, flat_top_size_x, flat_top_size_y)

# -----------------------------
# Load + map phase mask to simulation grid
# -----------------------------
mask_phase = load_phase_mask_excel(phase_mask_xlsx)
mask_phase = convert_phase_units(mask_phase, phase_units)

mask_Ny, mask_Nx = mask_phase.shape
mask_Lx = mask_Nx * mask_pitch
mask_Ly = mask_Ny * mask_pitch

# How many simulation pixels correspond to the physical mask size?
mask_sim_Nx = int(np.round(mask_Lx / dx))
mask_sim_Ny = int(np.round(mask_Ly / dy))
mask_sim_Nx = max(1, min(mask_sim_Nx, Nx))
mask_sim_Ny = max(1, min(mask_sim_Ny, Ny))

#bilineare Glättung, Mittelung,
#mask_phase_resized = resize_phase_phasor(mask_phase, (mask_sim_Ny, mask_sim_Nx))

#nur Kopieren eines Eingabepixels auf einen Output-Block (stückweise konstant
#mask_phase_resized = resize_phase_phasor_nearest(mask_phase, (mask_sim_Ny, mask_sim_Nx))

#directly copy phase
mask_phase_resized = resize_phase_nearest_direct(mask_phase, (mask_sim_Ny, mask_sim_Nx))


phase_map = np.zeros((Ny, Nx), dtype=np.float32)
y0 = Ny//2 - mask_sim_Ny//2
x0 = Nx//2 - mask_sim_Nx//2
phase_map[y0:y0+mask_sim_Ny, x0:x0+mask_sim_Nx] = mask_phase_resized

# Field at z=0
U0 = (A_in * np.exp(1j*phase_map)).astype(np.complex64)

# -----------------------------
# Angular spectrum propagation (iterative in z)
# -----------------------------
kz = angular_spectrum_kz(Nx, Ny, dx, dy, k0)
A = np.fft.fft2(U0).astype(np.complex64)

Nz = int(np.round((z_max - z_min)/dz)) + 1
z_list = z_min + np.arange(Nz, dtype=np.float32) * dz

Hdz = np.exp(1j * kz * dz).astype(np.complex64)

ix0 = Nx//2  # x=0 column
I_yz = np.empty((Ny, Nz), dtype=np.float32)

for j in range(Nz):
    if j > 0:
        A *= Hdz
    Uz = np.fft.ifft2(A)
    I_yz[:, j] = (np.abs(Uz[:, ix0])**2).astype(np.float32)

# -----------------------------
# Plot: I(x=0, y, z)
# -----------------------------
extent = [z_list[0]*1e6, z_list[-1]*1e6, y[0]*1e6, y[-1]*1e6]  # z [µm], y [µm]
plt.figure(figsize=(7, 5))
plt.imshow(I_yz, origin="lower", aspect="auto", extent=extent)
plt.xlabel("z [µm]")
plt.ylabel("y [µm]")
plt.title(r"Intensity slice $I(x=0, y, z)$ (Angular Spectrum)")
plt.colorbar(label="arb. units")
plt.tight_layout()
plt.show()

# Optional sanity: input intensity and phase
plt.figure(figsize=(6, 5))
plt.imshow(np.abs(U0)**2, origin="lower",
           extent=[x[0]*1e6, x[-1]*1e6, y[0]*1e6, y[-1]*1e6])
plt.xlabel("x [µm]")
plt.ylabel("y [µm]")
plt.title(r"Input intensity $|U(x,y,z=0)|^2$")
plt.colorbar(label="arb. units")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 5))
plt.imshow(phase_map, origin="lower",
           extent=[x[0]*1e6, x[-1]*1e6, y[0]*1e6, y[-1]*1e6])
plt.xlabel("x [µm]")
plt.ylabel("y [µm]")
plt.title("Mapped phase mask on simulation grid [rad]")
plt.colorbar(label="rad")
plt.tight_layout()
plt.show()
