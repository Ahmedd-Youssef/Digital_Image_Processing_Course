# ==============================================================================
# Digital Image Processing (DIP) - Section 4
# Spatial Domain Filtering (Neighborhood Processing):
# 1. Average Filter (Low Pass / Smoothing - 3x3 Mean Mask)
# 2. Median Filter (Non-Linear Order-Statistic - 3x3 Neighborhood)
# 3. Sobel Operator (First-Order Derivative Edge Detection)
# 4. Laplacian Operator (Second-Order Derivative Edge Detection)
# ==============================================================================


# ------------------------------------------------------------------------------
# 1. Average Filter (Low Pass Spatial Domain Filtering)
# ------------------------------------------------------------------------------
# Low Pass SPatial Domain Filtering
# to observe the blurring effect
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Read the image
img=Image.open("avg_med_image.png").convert("RGB")
# Convert PIL Image to NumPy array
img_array = np.array(img)

# Obtain number of rows and columns
# of the image
m, n, _ = img_array.shape # Get shape from NumPy array

# Develop Averaging filter(3, 3) mask
mask = np.ones([3, 3], dtype = int)
mask = mask / 9

# Convolve the 3X3 mask over the image
img_new = np.zeros([m, n])

for i in range(1, m-1):
    for j in range(1, n-1):
        temp = img_array[i-1, j-1, :] * mask[0, 0] + \
               img_array[i-1, j, :] * mask[0, 1] + \
               img_array[i-1, j + 1, :] * mask[0, 2] + \
               img_array[i, j-1, :] * mask[1, 0] + \
               img_array[i, j, :] * mask[1, 1] + \
               img_array[i, j + 1, :] * mask[1, 2] + \
               img_array[i + 1, j-1, :] * mask[2, 0] + \
               img_array[i + 1, j, :] * mask[2, 1] + \
               img_array[i + 1, j + 1, :] * mask[2, 2]

        img_new[i, j]= np.mean(temp) # Take the mean of the color channels

img_new = img_new.astype(np.uint8)
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(img_array) # Use img_array for displaying the original image
plt.title("Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img_new, cmap='gray') # Use cmap='gray' for grayscale output
plt.title(f"Average Filter ({3}x{3})")
plt.axis("off")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------------------------
# 2. Median Filter (Median Spatial Domain Filtering)
# ------------------------------------------------------------------------------
# Median Spatial Domain Filtering

# Traverse the image. For every 3X3 area,
# find the median of the pixels and
# replace the center pixel by the median
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2


# Read the image
img = Image.open("avg_med_image.png").convert("RGB")
# Convert PIL Image to NumPy array
img_array = np.array(img)

# Obtain number of rows and columns and channels
m, n, c = img_array.shape

img_new1 = np.zeros_like(img_array, dtype=np.uint8) # Create a new array with the same shape and type

for k in range(c): # Iterate over each color channel
    for i in range(1, m-1):
        for j in range(1, n-1):
            temp = [img_array[i-1, j-1, k],
                   img_array[i-1, j, k],
                   img_array[i-1, j + 1, k],
                   img_array[i, j-1, k],
                   img_array[i, j, k],
                   img_array[i, j + 1, k],
                   img_array[i + 1, j-1, k],
                   img_array[i + 1, j, k],
                   img_array[i + 1, j + 1, k]]

            temp = sorted(temp)
            img_new1[i, j, k]= temp[4] # Median is the 5th element in a sorted list of 9


plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(img_array) # Use img_array for displaying the original image
plt.title("Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img_new1) # Display the color filtered image
plt.title(f"Median Filter ({3}x{3})")
plt.axis("off")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------------------------
# 3. Sobel Operator (First-Order Derivative Edge Detection)
# ------------------------------------------------------------------------------
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Read image and convert to grayscale
img = Image.open("sob_lap-image.png").convert("L")
img = np.array(img, dtype=float)

# Sobel kernels
Gx = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

Gy = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
])

# Get image dimensions
rows, cols = img.shape

# Initialize gradient images
gradient_x = np.zeros((rows, cols))
gradient_y = np.zeros((rows, cols))

# Apply Sobel convolution pixel by pixel
for i in range(1, rows - 1):
    for j in range(1, cols - 1):

        region = img[i-1:i+2, j-1:j+2]

        gradient_x[i, j] = np.sum(region * Gx)
        gradient_y[i, j] = np.sum(region * Gy)

# Calculate gradient magnitude
magnitude = np.sqrt(gradient_x**2 + gradient_y**2)

# Normalize to 0-255
magnitude = magnitude / magnitude.max() * 255

# Display results
plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(gradient_x, cmap='gray')
plt.title("Sobel X")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(magnitude, cmap='gray')
plt.title("Sobel Edge Detection")
plt.axis("off")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------------------------
# 4. Laplacian Operator (Second-Order Derivative Edge Detection)
# ------------------------------------------------------------------------------
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Read image and convert to grayscale
img = Image.open("sob_lap-image.png").convert("L")
img = np.array(img, dtype=float)

# Laplacian kernel (4-neighborhood)
kernel = np.array([
    [ 0, -1,  0],
    [-1,  4, -1],
    [ 0, -1,  0]
])

# Image dimensions
rows, cols = img.shape

# Initialize output image
laplacian = np.zeros((rows, cols))

# Apply convolution pixel by pixel
for i in range(1, rows - 1):
    for j in range(1, cols - 1):

        region = img[i-1:i+2, j-1:j+2]

        laplacian[i, j] = np.sum(region * kernel)

# Absolute values
laplacian = np.abs(laplacian)

# Normalize to 0-255
laplacian = laplacian / laplacian.max() * 255

# Display results
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(laplacian, cmap='gray')
plt.title("Laplacian Edge Detection")
plt.axis("off")

plt.tight_layout()
plt.show()
