import cv2
import numpy as np

# Load left and right images
img_left = cv2.imread("L_52350000000.jpg")
img_right = cv2.imread("R_52350000000.jpg")

# Initialize ORB detector
orb = cv2.ORB_create(nfeatures=1000)

# Detect and compute keypoints + descriptors
kp1, des1 = orb.detectAndCompute(img_left, None)
kp2, des2 = orb.detectAndCompute(img_right, None)

# Match descriptors using Hamming distance
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = bf.match(des1, des2)

# Sort matches by distance (quality)
matches = sorted(matches, key=lambda x: x.distance)

# Draw top matches
matched_img = cv2.drawMatches(img_left, kp1, img_right, kp2, matches[:], None, flags=2)

cv2.imshow("ORB Matches", matched_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
