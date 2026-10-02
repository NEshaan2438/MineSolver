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
        return None

    boardX1, boardY1, boardWidth, boardHeight = cv2.boundingRect(largestContour)
    boardX2 = boardX1 + boardWidth
    boardY2 = boardY1 + boardHeight

    croppedFrame = readFrame[boardY1 : boardY2, boardX1 : boardX2]

    return croppedFrame


def tileSize(initFrame, erodeSize, inverted):
    # find the exact borders between two greens for solver init

    hsvInitFrame = cv2.cvtColor(initFrame, cv2.COLOR_BGR2HSV)
    
    if not inverted:
        lowerTile = np.array([35, 50, 210])
        upperTile = np.array([40, 255, 230])
    else:
        lowerTile = np.array([35, 50, 200])
        upperTile = np.array([40, 255, 210])


    maskedTiles = cv2.inRange(hsvInitFrame, lowerTile, upperTile)
    erodedTiles = cv2.erode(maskedTiles, cv2.getStructuringElement(cv2.MORPH_RECT, (erodeSize, erodeSize)))

    contours, hierarchy = cv2.findContours(erodedTiles, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largestContour = max(contours, key=cv2.contourArea)
    else:
        print("no contour found")
        return None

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

        for c in range(columns):
            colStart = c * tileWidth
            cv2.line(gridFrame, (colStart, 0), (colStart, imgHeight), (255, 0, 0))

        print(tileWidth)
        print(tileHeight)
            
    elif erodeSize == 3:
        print("tile candidate is not a square, re-eroding")
        print(tileWidth)
        print(tileHeight)
        return tileSize(initFrame, 5, inverted)

    elif inverted == False:
        print("inverting to try again")
        invertedFrame = cv2.bitwise_not(initFrame)
        print(tileWidth)
        print(tileHeight)
        return tileSize(initFrame, 3, True)

    else:
        print("unknown error")
        return None

    return {"frame": gridFrame, "rowCount": rows, "columnCount": columns, "tileHeight": tileHeight, "tileWidth": tileWidth}

def readFrame(frameData):
    gridArray = []

    for row in range(frameData.get("rowCount")):
        currentRow = []
        
        for col in range(frameData.get("columnCount")):
            analyzeHeight = round((row + 0.5) * frameData.get("tileHeight"))
            analyzeWidth = round((col + 0.5) * frameData.get("tileWidth"))

            b, g, r = frameData.get("frame")[analyzeHeight, analyzeWidth]

            # 0-8, uncovered + tile readings
            # 9, covered, no flag
            # 10, covered, flagged
            # 11, confirmed bomb
            # order diff bc opencv uses bgr but my brain uses rgb
            match (r, g, b):
                case (210, 185, 157) | (224, 196, 164):
                    currentRow.append(0)
                case (57, 116, 204):
                    currentRow.append(1)
                case (80, 140, 70):
                    currentRow.append(2)
                case (194, 63, 56):
                    currentRow.append(3)
                case (123, 31, 162):
                    currentRow.append(4)
                case (194, 24, 91):
                    currentRow.append(5)
                case (0, 151, 167):
                    currentRow.append(6)
                case (0, 0, 0):
                    currentRow.append(7)
                case (117, 117, 117):
                    currentRow.append(8)
                case (179, 214, 102) | (172, 208, 95):
                    currentRow.append(9)
                case _:
                    print(f"reading error on cell {row}, {col}")
                    print(f"reading error on coordinate {analyzeHeight}, {analyzeWidth}")
                    print(f"color read: {r}, {g}, {b}")

                    cv2.imshow("preview", frameData.get("frame"))
                    cv2.waitKey(0)

                    return None
        gridArray.append(currentRow)

    return gridArray
                

testFrame = cv2.imread("screenshots/test5.png")
croppedTestFrame = identifyCropping(testFrame)
gridFrameData = tileSize(croppedTestFrame, 3, False)
readGrid = readFrame(gridFrameData)

print(readGrid)