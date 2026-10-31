# 🎓 Digital Image Processing (DIP) — Section 4
## Visual Algorithm Guide & Pseudocode
### Spatial Domain Filtering: Average, Median, Sobel & Laplacian

> **For Teaching Assistants & Students:**  
> This guide visually breaks down neighborhood (mask-based) filtering in the spatial domain **before** writing Python code.  
> *Tip: In VS Code, press `Ctrl + K, V` to open the visual Markdown Preview with interactive flowcharts and formulas.*

---

## 🗺️ The Big Picture: What Are We Doing?

In **Section 3** we used **point processing**: each output pixel depended on **one** input pixel, $s = T(r)$.  
In **Section 4** we use **neighborhood processing**: each output pixel depends on a **$3 \times 3$ window** around it:
$$g(x, y) = \sum_{s=-1}^{1} \sum_{t=-1}^{1} w(s, t)\, f(x+s,\ y+t)$$

```
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│                         SPATIAL FILTERS COVERED IN THIS SECTION                          │
└──────────────────────────────────────────────────────────────────────────────────────────┘

        SMOOTHING (Low Pass)                          SHARPENING / EDGES (High Pass)
   keeps slow changes, removes noise             keeps fast changes, flat regions → 0

 1. Average (linear)    2. Median (non-linear)    3. Sobel (1st deriv.)   4. Laplacian (2nd deriv.)
   1/9 ┌───┬───┬───┐     sort 9 values           Gx ┌──┬──┬──┐           ┌──┬──┬──┐
       │ 1 │ 1 │ 1 │     take the middle            │-1│ 0│ 1│           │ 0│-1│ 0│
       ├───┼───┼───┤     (index 4)                  │-2│ 0│ 2│           │-1│ 4│-1│
       │ 1 │ 1 │ 1 │                                │-1│ 0│ 1│           │ 0│-1│ 0│
       ├───┼───┼───┤     [10 10 11 11 12            └──┴──┴──┘           └──┴──┴──┘
       │ 1 │ 1 │ 1 │      12 13 13 255]          + Gy (transposed)       one kernel,
       └───┴───┴───┘           ↑ 12              |∇f| = √(Gx²+Gy²)       all directions
     sum = 1                 no weights            sum = 0                sum = 0
```

---

## 📍 Concept 1: The Sliding Window

```
  Step 1: place mask on (1,1)   Step 2: move right → (1,2)   ...   Last: (m-2, n-2)
  ┌───┬───┬───┬───┬───┐         ┌───┬───┬───┬───┬───┐
  │ ▓ │ ▓ │ ▓ │   │   │         │   │ ▓ │ ▓ │ ▓ │   │
  ├───┼───┼───┼───┼───┤         ├───┼───┼───┼───┼───┤
  │ ▓ │ ● │ ▓ │   │   │         │   │ ▓ │ ● │ ▓ │   │      ● = pixel being computed
  ├───┼───┼───┼───┼───┤         ├───┼───┼───┼───┼───┤      ▓ = its 3x3 neighborhood
  │ ▓ │ ▓ │ ▓ │   │   │         │   │ ▓ │ ▓ │ ▓ │   │
  ├───┼───┼───┼───┼───┤         ├───┼───┼───┼───┼───┤
  │   │   │   │   │   │         │   │   │   │   │   │
  └───┴───┴───┴───┴───┘         └───┴───┴───┴───┴───┘
```

### ⚠️ The Border Problem
All four programs loop with `range(1, m-1)` and `range(1, n-1)`, so the outermost one-pixel frame is **never computed** and keeps its initial value `0` → a thin **black border** in every output.

### ⚠️ Why `float` for Edge Detection?
Sobel and Laplacian produce **negative** values and values **above 255** (e.g. $760$). In `uint8` these would wrap around (Section 3: $250 + 50 = 44$). So the image is converted with `np.array(img, dtype=float)`, and only normalized to $[0, 255]$ at the end.

---

## 1️⃣ Algorithm 1: Average Filter (Mean, Low Pass)

### 💡 Concept
Replace each pixel by the **mean** of its 9 neighbors. Noise (random up/down deviations) cancels out, but edges are also softened.

$$w = \frac{1}{9}\begin{bmatrix} 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{bmatrix}$$

**Example:** $\{10, 12, 11, 13, 255, 12, 11, 10, 13\} \Rightarrow 347 / 9 \approx 38$ → the spike is spread, not removed.

> In the professor's code, the 9 products are computed for the 3 channels at once (`img_array[..., :]`), then `np.mean(temp)` averages R, G, B → the output is **grayscale** (`cmap='gray'`).

### 📋 Pseudocode
```text
ALGORITHM AverageFilter(RGB_IMG):
    1. m, n ← rows, cols of RGB_IMG
    2. mask ← ones(3, 3) / 9
    3. OUT ← zeros(m, n)
    4. FOR i from 1 TO m-2 DO:
         FOR j from 1 TO n-2 DO:
             temp ← Σ (over s,t in {-1,0,1})  RGB_IMG[i+s, j+t, :] * mask[s+1, t+1]
                    // temp = [R_avg, G_avg, B_avg]
             OUT[i, j] ← mean(temp)          // collapse 3 channels → gray
         END FOR
       END FOR
    5. OUT ← uint8(OUT)
    6. RETURN OUT
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Read["Read avg_med_image.png as RGB → img_array (m, n, 3)"]
    Read --> Mask["mask = ones(3,3) / 9"]
    Mask --> Init["img_new = zeros(m, n)"]
    Init --> Loop{"More interior pixels (i, j)?"}
    Loop -- Yes --> Sum["temp = Σ 9 neighbors × mask (per channel)"]
    Sum --> Mean["img_new[i, j] = mean(temp) over R,G,B"]
    Mean --> Loop
    Loop -- No --> Cast["img_new → uint8"]
    Cast --> Show["Display Original vs Average (gray)"]
    Show --> End([Done])
```

---

## 2️⃣ Algorithm 2: Median Filter (Non-Linear, Order Statistic)

### 💡 Concept
Sort the 9 neighbors and keep the **middle** one. Outliers (salt = 255, pepper = 0) go to the ends of the sorted list and are **ignored**.

```
  neighborhood                 sorted                         median
  ┌────┬────┬────┐
  │ 10 │ 12 │ 11 │     [10, 10, 11, 11, 12, 12, 13, 13, 255]     12
  │ 13 │255 │ 12 │  →    0   1   2   3  [4]  5   6   7   8   →  (noise gone)
  │ 11 │ 10 │ 13 │                       ↑
  └────┴────┴────┘                  temp[4]
```

> In the professor's code each channel `k` is filtered separately → the output keeps its **color**.

### 📋 Pseudocode
```text
ALGORITHM MedianFilter(RGB_IMG):
    1. m, n, c ← shape of RGB_IMG
    2. OUT ← zeros(m, n, c) as UINT8
    3. FOR k from 0 TO c-1 DO:                 // each color channel
         FOR i from 1 TO m-2 DO:
           FOR j from 1 TO n-2 DO:
               temp ← list of the 9 values RGB_IMG[i+s, j+t, k], s,t ∈ {-1,0,1}
               temp ← sort(temp)
               OUT[i, j, k] ← temp[4]          // 5th of 9 = median
           END FOR
         END FOR
       END FOR
    4. RETURN OUT
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Read["Read avg_med_image.png as RGB → img_array (m, n, c)"]
    Read --> Init["img_new1 = zeros_like(img_array, uint8)"]
    Init --> LoopK{"Next channel k?"}
    LoopK -- Yes --> LoopIJ{"More interior pixels (i, j)?"}
    LoopIJ -- Yes --> Collect["temp = 9 neighbor values of channel k"]
    Collect --> Sort["temp = sorted(temp)"]
    Sort --> Pick["img_new1[i, j, k] = temp[4]"]
    Pick --> LoopIJ
    LoopIJ -- No --> LoopK
    LoopK -- No --> Show["Display Original vs Median (color)"]
    Show --> End([Done])
```

---

## 3️⃣ Algorithm 3: Sobel Operator (Gradient, 1st Derivative)

### 💡 Concept
An edge is where the intensity **changes fast** → large first derivative. Sobel estimates the derivative in $x$ and $y$ with two kernels, then combines them:

$$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}
\quad
G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}
\quad
|\nabla f| = \sqrt{G_x^2 + G_y^2}$$

| Kernel | Measures change along | Detects |
| :--- | :--- | :--- |
| $G_x$ | horizontal (left → right) | **vertical** edges |
| $G_y$ | vertical (top → bottom) | **horizontal** edges |

### 📋 Pseudocode
```text
ALGORITHM Sobel(GRAY_IMG):
    1. img ← float(GRAY_IMG);  rows, cols ← shape
    2. gx ← zeros(rows, cols);  gy ← zeros(rows, cols)
    3. FOR i from 1 TO rows-2 DO:
         FOR j from 1 TO cols-2 DO:
             region ← img[i-1 : i+2, j-1 : j+2]      // 3x3 window
             gx[i, j] ← sum(region * Gx)
             gy[i, j] ← sum(region * Gy)
         END FOR
       END FOR
    4. magnitude ← sqrt(gx² + gy²)
    5. magnitude ← magnitude / max(magnitude) * 255    // normalize
    6. RETURN gx, magnitude
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Read["Read sob_lap-image.png as grayscale 'L' → float array"]
    Read --> Kernels["Define Gx and Gy"]
    Kernels --> Init["gradient_x, gradient_y = zeros(rows, cols)"]
    Init --> Loop{"More interior pixels (i, j)?"}
    Loop -- Yes --> Region["region = img[i-1:i+2, j-1:j+2]"]
    Region --> Conv["gradient_x = Σ region·Gx<br/>gradient_y = Σ region·Gy"]
    Conv --> Loop
    Loop -- No --> Mag["magnitude = √(gx² + gy²)"]
    Mag --> Norm["magnitude = magnitude / max × 255"]
    Norm --> Show["Display Original | Sobel X | Magnitude"]
    Show --> End([Done])
```

---

## 4️⃣ Algorithm 4: Laplacian Operator (2nd Derivative)

### 💡 Concept
$$\nabla^2 f \approx f(x+1,y) + f(x-1,y) + f(x,y+1) + f(x,y-1) - 4f(x,y)$$
The code uses the negated form (center $+4$, neighbors $-1$); after `np.abs` the sign does not matter.

```
  intensity            1st derivative (Sobel)     2nd derivative (Laplacian)
       ┌─────               ┌┐                           ┌┐
       │                    ││                       ────┘│┌────
  ─────┘               ─────┘└─────                       └┘
  step edge            one thick peak              +/− pair → "double edge"
                                                   edge = zero-crossing
```
- ✅ Single kernel, responds to edges in **all directions** (isotropic).
- ❌ An isolated noisy pixel gives a **huge** response → very **noise-sensitive**.

### 📋 Pseudocode
```text
ALGORITHM Laplacian(GRAY_IMG):
    1. img ← float(GRAY_IMG);  rows, cols ← shape
    2. kernel ← [[0,-1,0], [-1,4,-1], [0,-1,0]]
    3. lap ← zeros(rows, cols)
    4. FOR i from 1 TO rows-2 DO:
         FOR j from 1 TO cols-2 DO:
             region ← img[i-1 : i+2, j-1 : j+2]
             lap[i, j] ← sum(region * kernel)
         END FOR
       END FOR
    5. lap ← |lap|
    6. lap ← lap / max(lap) * 255
    7. RETURN lap
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Read["Read sob_lap-image.png as grayscale 'L' → float array"]
    Read --> Kernel["kernel = [[0,-1,0],[-1,4,-1],[0,-1,0]]"]
    Kernel --> Init["laplacian = zeros(rows, cols)"]
    Init --> Loop{"More interior pixels (i, j)?"}
    Loop -- Yes --> Region["region = img[i-1:i+2, j-1:j+2]"]
    Region --> Conv["laplacian[i, j] = Σ region·kernel"]
    Conv --> Loop
    Loop -- No --> Abs["laplacian = |laplacian|"]
    Abs --> Norm["laplacian = laplacian / max × 255"]
    Norm --> Show["Display Original vs Laplacian"]
    Show --> End([Done])
```

---

## 📊 Summary Comparison for Students

| Filter | Category | Linear? | Rule | Output in code | Best for | Weakness |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **1. Average** | Low pass | ✅ | $\frac{1}{9}\sum$ of 9 neighbors | Grayscale (channels averaged) | Gaussian noise | Blurs edges; spreads salt & pepper |
| **2. Median** | Low pass | ❌ | `sorted(temp)[4]` | Color (per channel) | Salt & pepper noise, keeps edges | Slower (sorting) |
| **3. Sobel** | High pass, 1st derivative | ✅ | $\sqrt{G_x^2 + G_y^2}$ | Gray edge magnitude | Robust edge detection | Thick edges, 2 kernels |
| **4. Laplacian** | High pass, 2nd derivative | ✅ | $4f - (\text{4 neighbors})$ | Gray $\lvert\nabla^2 f\rvert$ | Fine detail, all directions, sharpening | Very noise-sensitive, double edges |

> **Rule of thumb:** smoothing masks **sum to 1**, edge masks **sum to 0**. Smooth first, then detect edges.
