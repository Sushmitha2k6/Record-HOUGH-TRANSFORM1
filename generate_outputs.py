import os
import shutil
import cv2
import numpy as np

os.environ['MPLCONFIGDIR'] = r'C:\Users\LENOVO\.gemini\antigravity\brain\b768dafa-3595-483f-97f3-a6502a8b1ef6\scratch'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

repo_dir = r'C:\Users\LENOVO\.gemini\antigravity\scratch\Record-HOUGH-TRANSFORM1'
assets_dir = os.path.join(repo_dir, 'assets')
os.makedirs(assets_dir, exist_ok=True)

src_img = r'C:\Users\LENOVO\.gemini\antigravity\brain\b768dafa-3595-483f-97f3-a6502a8b1ef6\.user_uploaded\media_1796136299523_feff019e.png'
dest_img = os.path.join(repo_dir, 'road.jpg')

# Read source image and save cleanly as road.jpg in root and assets/
image = cv2.imread(src_img)
print('Image shape:', image.shape)
cv2.imwrite(dest_img, image)
cv2.imwrite(os.path.join(assets_dir, 'road.jpg'), image)

h, w = image.shape[:2]
aspect = w / h
fig_w = 8
fig_h = fig_w / aspect

# Step 2: Input Image
fig, ax = plt.subplots(figsize=(fig_w, fig_h))
ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
ax.set_title('Input Image')
ax.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(assets_dir, 'output_1_input.png'), bbox_inches='tight', dpi=150)
plt.close()

# Step 3: Grayscale Image
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
fig, ax = plt.subplots(figsize=(fig_w, fig_h))
ax.imshow(gray_image, cmap='gray')
ax.set_title('Grayscale Image')
ax.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(assets_dir, 'output_2_grayscale.png'), bbox_inches='tight', dpi=150)
plt.close()

# Step 4: Edge Detection (Canny)
edges = cv2.Canny(gray_image, threshold1=100, threshold2=200)
fig, ax = plt.subplots(figsize=(fig_w, fig_h))
ax.imshow(edges, cmap='gray')
ax.set_title('Canny Edge Detector')
ax.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(assets_dir, 'output_3_canny.png'), bbox_inches='tight', dpi=150)
plt.close()

# Step 5: Hough Transform
lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=100, minLineLength=50, maxLineGap=10)
print('Lines detected:', 0 if lines is None else len(lines))
output_image = image.copy()

if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line.ravel()
        cv2.line(output_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

fig, ax = plt.subplots(figsize=(fig_w, fig_h))
ax.imshow(cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB))
ax.set_title('Hough Transform - Line Detection')
ax.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(assets_dir, 'output_4_hough.png'), bbox_inches='tight', dpi=150)
plt.close()

print('All lane detection outputs generated successfully!')
