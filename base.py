import cv2
import numpy as np
import face_recognition

imgBabar = face_recognition.load_image_file("ImageBasic/babar.jpeg")
imgBabar = cv2.cvtColor(imgBabar, cv2.COLOR_BGR2RGB)
imgTestBabar = face_recognition.load_image_file("ImageBasic/babar_test.jpeg")
imgTestBabar = cv2.cvtColor(imgTestBabar, cv2.COLOR_BGR2RGB)

faceLoc =  face_recognition.face_locations(imgBabar)[0]
encodeBabar = face_recognition.face_encodings(imgBabar)[0]
cv2.rectangle(imgBabar, (faceLoc[3], faceLoc[0]), (faceLoc[1], faceLoc[2]), (0,255,0), 2)

faceLocTest =  face_recognition.face_locations(imgTestBabar)[0]
encodeBabarTest = face_recognition.face_encodings(imgTestBabar)[0]
cv2.rectangle(imgTestBabar, (faceLocTest[3], faceLocTest[0]), (faceLocTest[1], faceLocTest[2]), (0,255,0), 2)

results = face_recognition.compare_faces([encodeBabar], encodeBabarTest)
faceDist = face_recognition.face_distance([encodeBabar], encodeBabarTest)
print(results, faceDist)
cv2.putText(imgTestBabar, f"{bool(results)} {round(faceDist[0], 2)}", (25,25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)

cv2.imshow("Babar Azam", imgBabar)
cv2.imshow("Babar Test", imgTestBabar)
cv2.waitKey(0)