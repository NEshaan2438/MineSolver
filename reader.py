import cv2
import numpy as np

def cropBoard(readFrame):
    hsvFrame = cv2.cvtColor(readFrame, cv2.COLOR_BGR2HSV)

    lowerBound = np.array([35, 50, 50])
    upperBound = np.array([40, 255, 255])

    maskedFrame = cv2.inRange(hsvFrame, lowerBound, upperBound)

    cv2.imshow("preview", maskedFrame)
    cv2.waitKey(0)

testFrame = cv2.imread("screenshots/test1.png")

cropBoard(testFrame)
