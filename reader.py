import cv2
import numpy as np

def identifyCropping(readFrame):
    hsvFrame = cv2.cvtColor(readFrame, cv2.COLOR_BGR2HSV)

    # uncovered green tiles
    lowerGreen = np.array([35, 50, 50])
    upperGreen = np.array([40, 255, 255])
    maskedGreen = cv2.inRange(hsvFrame, lowerGreen, upperGreen)

    # revealed tan tiles
    lowerTan = np.array([10, 30, 100])
    upperTan = np.array([25, 200, 255])
    maskedTan = cv2.inRange(hsvFrame, lowerTan, upperTan)

    # merge
    maskedFrame = cv2.bitwise_or(maskedGreen, maskedTan)

    contours = cv2.findContours(maskedFrame, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if contours:
        largestContour = max(contours, key=cv2.contourArea)
    else:
        print("no contour found")
        return

    boardX1, boardY1, boardWidth, boardHeight = cv2.boundingRect(largestContour)
    boardX2 = boardX1 + boardWidth
    boardY2 = boardY1 + boardHeight

    croppedFrame = readFrame[boardY1 : boardY2, boardX1 : boardX2]

    return croppedFrame


def tileSize(initFrame):
    # find the exact borders between two greens for solver init
    hsvInitFrame = cv2.cvtColor(initFrame, cv2.COLOR_BGR2HSV)
    lowerTile = np.array([35, 50, 210])
    upperTile = np.array([40, 255, 230])
    maskedTiles = cv2.inRange(hsvInitFrame, lowerTile, upperTile)
    erodedTiles = cv2.erode(maskedTiles, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))


    contours, hierarchy = cv2.findContours(erodedTiles, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largestContour = max(contours, key=cv2.contourArea)
    else:
        print("no contour found")
        return

    cv2.imshow("preview", maskedTiles)
    cv2.waitKey(0)
    cv2.imshow("preview", erodedTiles)

    tileWidth, tileHeight = cv2.boundingRect(largestContour)[2:]

    # draw a grid for debug purposes right now
    if abs(tileWidth - tileHeight) < 20:
        gridFrame = initFrame.copy()
        imgHeight = gridFrame.shape[0]
        imgWidth = gridFrame.shape[1]

        while imgHeight % tileHeight != 0:
            tileHeight += 1
        while imgWidth % tileWidth != 0:
            tileWidth += 1

        rows = round(imgHeight / tileHeight)
        columns = round(imgWidth / tileWidth)

        for r in range(rows):
            rowStart = r * tileHeight
            # blue cuz why not
            cv2.line(gridFrame, (0, rowStart), (imgWidth, rowStart), (255, 0, 0))

        for r in range(columns):
            colStart = r * tileWidth
            # blue cuz why not
            cv2.line(gridFrame, (colStart, 0), (colStart, imgHeight), (255, 0, 0))
            
    else:
        print("tile candidate is not a square")
        print(tileWidth)
        print(tileHeight)
        return

    cv2.imshow("preview", gridFrame)
    cv2.waitKey(0)

testFrame = cv2.imread("screenshots/test1.png")
croppedTestFrame = identifyCropping(testFrame)
tileSize(croppedTestFrame)