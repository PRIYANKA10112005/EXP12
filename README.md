# EXP_12
# Face Detection using Haar Cascades with OpenCV and Matplotlib
# Name : PRIYANKA P
# Reg no : 212224230212

## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`  
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`  
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files 
### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image  
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces  
- Step 3: Draw white rectangles around detected faces with thickness 10  
- Step 4: Return the processed image with rectangles  

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image  
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes  
- Step 3: Draw white rectangles around detected eyes with thickness 10  
- Step 4: Return the processed image with rectangles  

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images  
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted  

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`  
- Step 2: Loop to continuously read frames from webcam  
- Step 3: Apply `detect_face()` function on each frame  
- Step 4: Display the video frame with rectangles around detected faces  
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed  
- Step 6: Release video capture and destroy all OpenCV windows  

## Program :
```PY
import cv2

print("Version:", cv2.__version__)
print("CascadeClassifier:", hasattr(cv2, "CascadeClassifier"))
print("Haar Cascade Path:", cv2.data.haarcascades)

import cv2
import matplotlib.pyplot as plt

# Step 1: Read images in grayscale
image1 = cv2.imread(
    r"face.jpeg",
    cv2.IMREAD_GRAYSCALE
)

image2 = cv2.imread(
    r"group.jpeg",
    cv2.IMREAD_GRAYSCALE
)

if image1 is None or image2 is None:
    raise FileNotFoundError("Check image paths")


# Step 2: Load Haar Cascade classifiers
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye_tree_eyeglasses.xml"
)

if face_cascade.empty() or eye_cascade.empty():
    raise RuntimeError("Cascade files not loaded")


# Step 3: Face detection
def detect_faces(gray_image):

    result = gray_image.copy()

    faces = face_cascade.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    print("Faces detected:", len(faces))

    for (x, y, w, h) in faces:

        cv2.rectangle(
            result,
            (x, y),
            (x+w, y+h),
            255,
            2
        )

    return result


# Step 4: Improved eye detection
def detect_eyes(gray_image):

    result = gray_image.copy()

    faces = face_cascade.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in faces:

        # Extract upper 60% of face
        upper_face = gray_image[
            y:y + int(h * 0.60),
            x:x+w
        ]

        eye_roi = result[
            y:y + int(h * 0.60),
            x:x+w
        ]

        # Detect both eyes
        eyes = eye_cascade.detectMultiScale(
            upper_face,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(10, 10)
        )

        print("Eyes detected:", len(eyes))

        # Draw rectangles
        for (ex, ey, ew, eh) in eyes:

            cv2.rectangle(
                eye_roi,
                (ex, ey),
                (ex+ew, ey+eh),
                255,
                2
            )

    return result


# Step 5: Detect faces in both images
face1 = detect_faces(image1)
face2 = detect_faces(image2)


# Step 6: Detect eyes only in individual image
eye1 = detect_eyes(image1)


# Step 7: Display output
plt.figure(figsize=(12, 16))

# INPUT IMAGES
plt.subplot(3, 2, 1)
plt.imshow(image1, cmap="gray")
plt.title("Input Image 1")
plt.axis("on")

plt.subplot(3, 2, 2)
plt.imshow(image2, cmap="gray")
plt.title("Input Group Image")
plt.axis("on")


# FACE DETECTION
plt.subplot(3, 2, 3)
plt.imshow(face1, cmap="gray")
plt.title("Face Detection - Individual")
plt.axis("on")

plt.subplot(3, 2, 4)
plt.imshow(face2, cmap="gray")
plt.title("Face Detection - Group")
plt.axis("on")


# EYE DETECTION
plt.subplot(3, 2, 5)
plt.imshow(eye1, cmap="gray")
plt.title("Eye Detection - Individual Only")
plt.axis("on")

plt.subplot(3, 2, 6)
plt.axis("off")

plt.tight_layout()
plt.show()

```

## Output :

### INPUT IMAGES :

<img width="1368" height="467" alt="image" src="https://github.com/user-attachments/assets/0424909a-c162-437c-a50a-1485922d332b" />


### FACE DETECTION :
<img width="1360" height="473" alt="image" src="https://github.com/user-attachments/assets/79de35da-364e-41fc-bd92-a9eee292fd9d" />



### EYE DETECTION :
<img width="742" height="512" alt="image" src="https://github.com/user-attachments/assets/36a9b379-108b-4fe9-8182-a3cd0d4257a5" />


## Result :

Thus, to write a Python program using OpenCV to perform image manipulations for the given objectives is executed sucessfully.
