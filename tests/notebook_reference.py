"""Verbatim copies of the notebook functions (cells 5 and 8), used only to
check that the package reproduces them exactly. Do not edit."""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def load_and_resize_image(img, new_size=(224, 224)):
    # Resize the image
    resized_img = cv2.resize(img, new_size)
    return resized_img

# Function to extract the foreground by creating a mask to exclude the black background
def extract_foreground(image):
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    foreground_mask = grayscale > 0
    foreground = cv2.bitwise_and(image, image, mask=foreground_mask.astype(np.uint8))
    return foreground, foreground_mask
def preprocess_shiny(image):
    # Apply Gaussian Blur
    blurred = cv2.GaussianBlur(image, (5, 5), 0)

    # Convert to HSV and split the channels
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Apply CLAHE to the Value channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v = clahe.apply(v)

    # Merge the HSV channels back together
    hsv_clahe = cv2.merge([h, s, v])

    # Convert back to BGR
    result = cv2.cvtColor(hsv_clahe, cv2.COLOR_HSV2BGR)
    return result
# Function to calculate the peak of the green color in the image
def calculate_green_peak(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist_hue = cv2.calcHist([hsv], [0], None, [180], [0, 180])
    green_peak = np.argmax(hist_hue[25:85]) + 25
    return green_peak

# Function to determine the lower bound of the green color based on the peak
def set_lower_green(green_peak):
    if green_peak <= 29:
        a = 25
    elif 30 <= green_peak <= 34:
        a = green_peak
    elif 35 <= green_peak <= 39:
        a = 30
    elif 40 <= green_peak <= 43:
        a = 35
    elif 44 <= green_peak <= 50:
        a = 25
    elif green_peak >= 51:
        a = 30
    else:
        a = green_peak - 10
    return a

# Function to threshold the image for green regions
def threshold_green(image, green_peak):
    a = set_lower_green(green_peak)
    lower_green = np.array([a, 30, 30])
    upper_green = np.array([85, 255, 255])
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    return green_mask

# Function to separate and refine green and non-green regions
def separate_regions(image, green_mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
    non_green_mask = cv2.bitwise_not(green_mask)
    green_region = cv2.bitwise_and(image, image, mask=green_mask)
    non_green_region = cv2.bitwise_and(image, image, mask=non_green_mask)
    return green_region, non_green_region


# Function to calculate area percentages
def calculate_area_percentages(green_mask, non_green_region, foreground_mask):
    green_area = np.sum(green_mask > 0)
    # Calculate the non-green area by subtracting the green mask from the foreground mask
    non_green_area = np.sum((foreground_mask > 0) & (green_mask == 0))

    total_area = np.sum(foreground_mask > 0)
    percentage_green = (green_area / total_area) * 100
    percentage_non_green = (non_green_area / total_area) * 100
    return percentage_green, percentage_non_green, green_area, non_green_area

def classify_plant_health(non_green_region):

    # Case 1: Early
    if (non_green_region <= 25): #before:20
        return "Slightly-infected"

    # Case 2: Medium Stage
    elif ((25 < non_green_region <= 55)): #before ago 45,,,,,,-> 50
        return "Moderately-infected"

    # Case 3: Medium Stage
    elif (55< non_green_region):
        return "Highly-infected"

    # If none of the cases match, return undefined
    else:
        return "Undefined"
def classify_plant_stress(green_region):

    # Case 1: Severe
    if (green_region <=40 ): #before:50,55
        return "High"

    # Case 2: Medium Stage
    elif ((40 < green_region <= 75)):  # before:80
        return "Medium"

    # Case 3: Early Stage
    elif (75 < green_region):
        return "Low"

    # If none of the cases match, return undefined
    else:
        return "Undefined"
# Function to segment spots based on color ranges
def segment_spots(hsv_image):

    # Define ranges for different colors in the HSV space
    brown_lower = np.array([10, 100, 20])
    brown_upper = np.array([20, 255, 200])
    red_lower = np.array([0, 100, 20])
    red_upper = np.array([25, 255, 255]) #updated#......changed in red1
    #red_upper = np.array([10, 255, 255])
    reddish_brown_lower = np.array([0, 100, 50])
    reddish_brown_upper = np.array([20, 255, 150])


    # Create masks for each color range and combine them
    brown_mask = cv2.inRange(hsv_image, brown_lower, brown_upper)
    red_mask = cv2.inRange(hsv_image, red_lower, red_upper)
    reddish_brown_mask = cv2.inRange(hsv_image, reddish_brown_lower, reddish_brown_upper)

    combined_mask = brown_mask | red_mask | reddish_brown_mask

    return combined_mask
def calculate_spot_density(combined_mask, hsv_image):
    # Create a mask for the leaf area (foreground)
    leaf_area_mask = cv2.inRange(hsv_image, np.array([0, 0, 1]), np.array([179, 255, 255]))
    leaf_area_pixels = cv2.countNonZero(leaf_area_mask)
    spot_pixels = cv2.countNonZero(combined_mask)
    density = spot_pixels / leaf_area_pixels if leaf_area_pixels > 0 else 0
    return density

def calculate_entropy(glcm):
    """
    Calculate entropy from the GLCM.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        entropy = -np.sum(glcm * np.log2(glcm + (glcm == 0)), axis=(0, 1))
    return entropy


# You will need to define or import your calculate_entropy function here as well.
# from your_module import calculate_entropy

def analyze_texture(image, distances=[1], angles=[0]):
    """
    Analyzes the texture of an image using GLCM without assigning labels.
    Returns a dictionary of GLCM features including contrast, energy, homogeneity, correlation, dissimilarity, and entropy.
    """
    # Normalize image to [0, 255] and convert to uint8
    image = (image.astype("float32") / image.max() * 255).astype('uint8')

    # Compute GLCM
    glcm = graycomatrix(image, distances=distances, angles=angles, levels=256, symmetric=True, normed=True)

    # Extract GLCM features
    features = {}
    for prop in ['contrast', 'homogeneity', 'energy', 'correlation', 'dissimilarity']:
        f = graycoprops(glcm, prop)
        for a, angle in enumerate(angles):
            for d, distance in enumerate(distances):
                features[f"{prop}_d{distance}_a{angle}"] = f[d, a]
    # Calculate entropy
    entropy = calculate_entropy(glcm)
    for a, angle in enumerate(angles):
        for d, distance in enumerate(distances):
            features[f"entropy_d{distance}_a{angle}"] = entropy[d, a]

    return features
