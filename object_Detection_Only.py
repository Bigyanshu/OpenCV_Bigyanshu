import cv2

cap = cv2.VideoCapture(0)

# Read two frames safely
ret, frame1 = cap.read()
ret2, frame2 = cap.read()

if not ret or not ret2:
    print("❌ Failed to grab initial frames. Check your webcam.")
    cap.release()
    cv2.destroyAllWindows()
    exit()

while cap.isOpened():
    diff = cv2.absdiff(frame1, frame2)

    if diff is None or diff.size == 0:
        print("❌ Empty frame detected. Skipping...")
        continue

    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    dilated = cv2.dilate(thresh, None, iterations=3)
    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        if cv2.contourArea(contour) < 1000:
            continue
        (x, y, w, h) = cv2.boundingRect(contour)
        cv2.rectangle(frame1, (x,y), (x+w, y+h), (0,255,0), 2)

    cv2.imshow("Motion Detection", frame1)
    cv2.imwrite("Motion Capture.jpg", frame1)   
    # shift frames
    frame1 = frame2
    ret, frame2 = cap.read()

    if not ret:
        print("❌ Frame not captured, exiting...")
        break

    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
print("Images saved as 'Motion Capture.jpg'.")
cv2.destroyAllWindows()
