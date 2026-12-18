from pathlib import Path
import sys
import numpy as np
base=Path(__file__).parent
sys.path.insert(0,str(base/'vision'))
import cv2
import mediapipe as mp
out=Path('outputs/video_retarget')
out.mkdir(parents=True,exist_ok=True)
video=cv2.VideoCapture(str(out/'forearm_spiral_75s_83s.mp4'))
options=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(base/'hand.task')),num_hands=3,min_hand_detection_confidence=.18,min_hand_presence_confidence=.22,min_tracking_confidence=.3)
points=np.full((200,3,21,3),np.nan)
with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
    for i in range(200):
        ok,frame=video.read()
        crop=frame[:,315:1025]
        rgb=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)
        hands=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
        for j,h in enumerate(hands.hand_landmarks):
            points[i,j]=[[p.x*710+315,p.y*720,p.z*710] for p in h]
        if i%10==0:
            print(i,[k.round().astype(int).tolist() for k in points[i,:,9,:2] if np.isfinite(k).all()])
np.save(out/'detected.npy',points)
print('counts',np.bincount(np.isfinite(points[:,:,0,0]).sum(axis=1)))

