# Lane Detection

## Aim

To implement a basic lane detection pipeline using OpenCV by completing missing code segments at specified locations.

---

## Learning Objective

* Understand each stage of image processing
* Learn how to build a complete computer vision pipeline
* Practice writing code in guided sections

---

## Software Used

* Anaconda – Python 3.7 / Python 3.x
* Jupyter Notebook / VS Code
* OpenCV (`cv2`)
* NumPy
* Matplotlib

---

## Algorithm & Explanation

---

### Step 1: Import Libraries

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
```

---

### Step 2: Read the Image

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread("road.jpg")
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Input Image')
plt.axis('off')
plt.show()
```

<img width="700" alt="Input Image" src="assets/output_1_input.png" />

---

### Step 3: Convert to Grayscale

```python
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
plt.imshow(gray_image, cmap='gray')
plt.title('Grayscale Image')
plt.axis('off')
plt.show()
```

<img width="700" alt="Grayscale Image" src="assets/output_2_grayscale.png" />

---

### Step 4: Edge Detection (Canny)

```python
edges = cv2.Canny(gray_image, threshold1=100, threshold2=200)
plt.imshow(edges, cmap='gray')
plt.title('Canny Edge Detector')
plt.axis('off')
plt.show()
```

<img width="700" alt="Canny Edge Detector" src="assets/output_3_canny.png" />

---

### Step 5: Hough Transform

```python
lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=100, minLineLength=50, maxLineGap=10)
output_image = image.copy()

if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line.ravel()  # Safely flattens the line array regardless of shape
        cv2.line(output_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

plt.imshow(cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB))
plt.title('Hough Transform - Line Detection')
plt.axis('off')
plt.show()
```

<img width="700" alt="Hough Transform - Line Detection" src="assets/output_4_hough.png" />

---

## Result

Thus, the lane detection pipeline is successfully implemented by completing the missing code sections. The system detects and highlights lane lines effectively.

---

## Developed By

* **Name:** SUSHMITHA S
* **Register No:** 212224230282
