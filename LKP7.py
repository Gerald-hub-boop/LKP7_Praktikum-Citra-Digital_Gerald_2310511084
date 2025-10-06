import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import os

outdir = "/Users/gerald/Downloads/Me/pcd_outputs"

os.makedirs(outdir, exist_ok=True)

N = 256
img = Image.new("L", (N, N), color=128)
draw = ImageDraw.Draw(img)

cx, cy, r = N//2, N//2, 50
for y in range(N):
    for x in range(N):
        dx, dy = x-cx, y-cy
        if dx*dx + dy*dy <= r*r:
            img.putpixel((x,y), 220)

for y in range(30, 80):
    for x in range(30, 200):
        img.putpixel((x,y), 40)

arr = np.array(img).astype(float)
X = np.linspace(0, 2*np.pi*8, N)
stripe = (20 * np.sin(X))[None, :]
arr += stripe

XX, YY = np.meshgrid(np.linspace(0,1,N), np.linspace(0,1,N))
arr += 15 * np.sin(2*np.pi*10*(XX+YY))

np.random.seed(0)
arr += np.random.normal(scale=8, size=(N,N))

arr = np.clip(arr, 0, 255).astype(np.uint8)
img = Image.fromarray(arr)

orig_path = os.path.join(outdir, "original_image.png")
img.save(orig_path)

plt.figure(figsize=(5,5))
plt.imshow(arr, cmap=None)
plt.title("Original synthetic image")
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "figure_original.png"))
plt.show()

center_row = arr[N//2, :].astype(float)
Nrow = len(center_row)
freqs = np.fft.fftfreq(Nrow, d=1.0)
spectrum = np.fft.fft(center_row)

plt.figure(figsize=(8,3))
plt.plot(center_row)
plt.title("Center row (spatial signal)")
plt.xlabel("pixel")
plt.ylabel("intensity")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "center_row_signal.png"))
plt.show()

mag = np.abs(spectrum)
half = Nrow//2
plt.figure(figsize=(8,3))
plt.plot(np.fft.fftshift(freqs), np.fft.fftshift(mag))
plt.title("1D FFT magnitude (center row)")
plt.xlabel("frequency (cycles/pixel)")
plt.ylabel("magnitude")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "center_row_spectrum.png"))
plt.show()

F = np.fft.fft2(arr)
Fshift = np.fft.fftshift(F)
magnitude_spectrum = np.log1p(np.abs(Fshift))

plt.figure(figsize=(5,5))
plt.imshow(magnitude_spectrum, cmap=None)
plt.title("2D Fourier magnitude (log scale)")
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "2d_fourier_magnitude.png"))
plt.show()

rows, cols = arr.shape
crow, ccol = rows//2, cols//2

def lowpass_reconstruct(img_arr, radius):
    F = np.fft.fft2(img_arr)
    Fs = np.fft.fftshift(F)
    Y, X = np.ogrid[:rows, :cols]
    mask = ((Y - crow)**2 + (X - ccol)**2) <= radius*radius
    Fs_lp = Fs * mask
    F_lp = np.fft.ifftshift(Fs_lp)
    recon = np.fft.ifft2(F_lp)
    return np.real(recon)

def highpass_reconstruct(img_arr, radius):
    F = np.fft.fft2(img_arr)
    Fs = np.fft.fftshift(F)
    Y, X = np.ogrid[:rows, :cols]
    mask = ((Y - crow)**2 + (X - ccol)**2) > radius*radius
    Fs_hp = Fs * mask
    F_hp = np.fft.ifftshift(Fs_hp)
    recon = np.fft.ifft2(F_hp)
    return np.real(recon)

lp = lowpass_reconstruct(arr, radius=20)
hp = highpass_reconstruct(arr, radius=20)

lp_clipped = np.clip(lp, 0, 255).astype(np.uint8)
hp_clipped = np.clip(np.abs(hp), 0, 255).astype(np.uint8)

Image.fromarray(lp_clipped).save(os.path.join(outdir, "lowpass_recon.png"))
Image.fromarray(hp_clipped).save(os.path.join(outdir, "highpass_recon.png"))

plt.figure(figsize=(5,5))
plt.imshow(lp_clipped, cmap=None)
plt.title("Low-pass reconstructed image (radius=20)")
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "figure_lowpass.png"))
plt.show()

plt.figure(figsize=(5,5))
plt.imshow(hp_clipped, cmap=None)
plt.title("High-pass reconstructed image (abs shown)")
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "figure_highpass.png"))
plt.show()

wavelet_info = {}
try:
    import pywt
    coeffs2 = pywt.dwt2(arr, 'haar')
    cA, (cH, cV, cD) = coeffs2

    coeffs2_denoised = (cA, (np.zeros_like(cH), np.zeros_like(cV), np.zeros_like(cD)))
    recon_denoised = pywt.idwt2(coeffs2_denoised, 'haar')
    recon_denoised = np.clip(recon_denoised, 0, 255).astype(np.uint8)

    def scale_view(x):
        x = x.astype(float)
        x = (x - x.min()) / (x.max() - x.min() + 1e-10) * 255
        return x.astype(np.uint8)
    cA_img = scale_view(cA)
    cH_img = scale_view(cH)
    cV_img = scale_view(cV)
    cD_img = scale_view(cD)
    Image.fromarray(cA_img).save(os.path.join(outdir, "wavelet_cA.png"))
    Image.fromarray(cH_img).save(os.path.join(outdir, "wavelet_cH.png"))
    Image.fromarray(cV_img).save(os.path.join(outdir, "wavelet_cV.png"))
    Image.fromarray(cD_img).save(os.path.join(outdir, "wavelet_cD.png"))
    Image.fromarray(recon_denoised).save(os.path.join(outdir, "wavelet_recon_denoised.png"))
    wavelet_info['method'] = 'pywt'
except Exception as e:

    wavelet_info['method'] = 'manual_haar'
    A = (arr[0::2,0::2].astype(float) + arr[1::2,0::2].astype(float) + arr[0::2,1::2].astype(float) + arr[1::2,1::2].astype(float)) / 4.0
    H = (arr[0::2,0::2].astype(float) - arr[1::2,0::2].astype(float) + arr[0::2,1::2].astype(float) - arr[1::2,1::2].astype(float)) / 4.0
    V = (arr[0::2,0::2].astype(float) + arr[1::2,0::2].astype(float) - arr[0::2,1::2].astype(float) - arr[1::2,1::2].astype(float)) / 4.0
    D = (arr[0::2,0::2].astype(float) - arr[1::2,0::2].astype(float) - arr[0::2,1::2].astype(float) + arr[1::2,1::2].astype(float)) / 4.0

    recon = np.zeros_like(arr, dtype=float)
    recon[0::2,0::2] = A
    recon[1::2,0::2] = A
    recon[0::2,1::2] = A
    recon[1::2,1::2] = A
    recon = np.clip(recon, 0, 255).astype(np.uint8)
    Image.fromarray((A - A.min())/(A.max()-A.min()+1e-10)*255 .astype(np.uint8)).save(os.path.join(outdir, "wavelet_cA.png"))
    Image.fromarray((H - H.min())/(H.max()-H.min()+1e-10)*255 .astype(np.uint8)).save(os.path.join(outdir, "wavelet_cH.png"))
    Image.fromarray((V - V.min())/(V.max()-V.min()+1e-10)*255 .astype(np.uint8)).save(os.path.join(outdir, "wavelet_cV.png"))
    Image.fromarray((D - D.min())/(D.max()-D.min()+1e-10)*255 .astype(np.uint8)).save(os.path.join(outdir, "wavelet_cD.png"))
    Image.fromarray(recon).save(os.path.join(outdir, "wavelet_recon_denoised.png"))

generated_files = sorted([f for f in os.listdir(outdir)])
print("Generated files in", outdir)
for f in generated_files:
    print("-", f)

result_paths = {
    "original": orig_path,
    "center_row_signal": os.path.join(outdir, "center_row_signal.png"),
    "center_row_spectrum": os.path.join(outdir, "center_row_spectrum.png"),
    "2d_fourier_magnitude": os.path.join(outdir, "2d_fourier_magnitude.png"),
    "lowpass_recon": os.path.join(outdir, "lowpass_recon.png"),
    "highpass_recon": os.path.join(outdir, "highpass_recon.png"),
    "wavelet_cA": os.path.join(outdir, "wavelet_cA.png"),
    "wavelet_cH": os.path.join(outdir, "wavelet_cH.png"),
    "wavelet_cV": os.path.join(outdir, "wavelet_cV.png"),
    "wavelet_cD": os.path.join(outdir, "wavelet_cD.png"),
    "wavelet_recon_denoised": os.path.join(outdir, "wavelet_recon_denoised.png"),
    "method_used_for_wavelet": wavelet_info.get('method', 'unknown')
}