## INSPIRED BY MURTAZA'S WORKSHOP YOUTUBE
import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime

path = "ImagesAttendance"
images = []
names = []
# This is the file names of the images
listNames = os.listdir(path)
print(listNames)

for name in listNames:
    # Reads image by making it a path
    img = cv2.imread(path + "/" + name)
    images.append(img)
    # Separates the .jpeg from the image name, adds to list of names
    names.append(os.path.splitext(name)[0])
print(names)

def getEncodings(images):
    encodeList = []
    #Go through all images, get a list of encodings
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encoding = face_recognition.face_encodings(img)[0]
        encodeList.append(encoding)
    return encodeList

def markAttendance(name):
   with open("Attendance.csv", "r+") as f:
       #Get all existing names in the attendance sheet
       myDataList = f.readlines()
       print(myDataList)
       nameList = []
       for line in myDataList:
           data = line.split(",")
           nameList.append(data[0])
       #Check if attendance already marked
       if name not in nameList:
           time = datetime.now().strftime("%H:%M:%S")
           f.writelines(name + "," + time + "\n" )



encodeKnownList = getEncodings(images)
print("Encoding complete")

#Start webcam
capture = cv2.VideoCapture(0)
while True:
    ret, frame = capture.read()
    #Resize webcam
    imgSmall = cv2.resize(frame, (0,0), None, 0.25, 0.25)
    imgSmall = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)

    #Get every face in the webcam currently
    facesInFrame = face_recognition.face_locations(imgSmall)

    #Get all encodings of those faces as a list
    encodingsInFrame = face_recognition.face_encodings(imgSmall, facesInFrame)

    #loop through both face locations and encodings
    for encodeFace, faceLoc in zip(encodingsInFrame, facesInFrame):
        #This returns a list of true and false depending on matches in list
        matches = face_recognition.compare_faces(encodeKnownList, encodeFace)
        #This returns a list comparing with both images, we need lowest
        faceDis = face_recognition.face_distance(encodeKnownList, encodeFace)
        matchIndex = np.argmin(faceDis)
        #Get the index of face
        y1, x2, y2, x1 = faceLoc
        # Since we scaled image down before
        y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        #If there is a match
        if bool(matches[matchIndex]):
            #Get the name of the match (same index in all lists)
            name = names[matchIndex].upper()
            cv2.putText(frame, name, (x1+6, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
            markAttendance(name)
        else:
            #If not a match, class as unknown
            cv2.putText(frame, "UNKNOWN", (x1 + 6, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)


    #Show the webcam
    cv2.imshow("Webcam", frame)
    cv2.waitKey(1)

