import cv2
import numpy as np

def indentifyCropping(readFrame):
    hsvFrame = cv2.cvtColor(readFrame, cv2.COLOR_BGR2HSV)

    lowerBound = np.array([35, 50, 50])
    upperBound = np.array([40, 255, 255])
    maskedFrame = cv2.inRange(hsvFrame, lowerBound, upperBound)

    contours, hierarchy = cv2.findContours(maskedFrame, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largestContour = max(contours, key=cv2.contourArea)
    else:
        print("no contour found")
        return

    boardX1, boardY1, boardWidth, boardHeight = cv2.boundingRect(largestContour)
    boardX2 = boardX1 + boardWidth
    boardY2 = boardY1 + boardHeight

    previewFrame = readFrame[boardY1 : boardY2, boardX1 : boardX2]

    cv2.imshow("preview", previewFrame)
    cv2.waitKey(0)

testFrame = cv2.imread("screenshots/test1.png")

indentifyCropping(testFrame)
