import cv2
import time

WAIT_BETWEEN_CAP = 2500
AMOUNT_OF_FRAMES  = 30
FOLDER_OUT = 'calib_imgs'
INDEX=1
cap = cv2.VideoCapture(INDEX)

# Set and check width
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f'width:{frame_width}, height: {frame_height}')

time.sleep(1)
for j in range(10): ret, frame = cap.read()

frames = []
if cap.isOpened():
    for i in range(0,AMOUNT_OF_FRAMES):
        for j in range(10): ret, frame = cap.read()

        if ret:
            print(f"[{i}]: showing frame")
            cv2.imshow('img',frame)
            cv2.waitKey(WAIT_BETWEEN_CAP)
            #time.sleep(WAIT_BETWEEN_CAP/1000)
            frames.append(frame)
            

        else:
            print("could not get frame")
else:
    print(f"Could not open cap")
cap.release()
cv2.destroyAllWindows()


for i, f in enumerate(frames):
    fname = f"{FOLDER_OUT}/{i:02d}.png"
    if cv2.imwrite(fname,f):
        print(f"Wrote image: {fname}")
    else:
        print(f"Failure writing image: {fname}")

