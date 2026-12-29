# Digital twin of the CAM3 chain
Run in order inside a private working folder (film segments, wall joints `calib/`, `prof/` public test photos and phone-photo registration are not in this repository):
s1 empty-scene alignment and rebuild; s2 camera pose from block joints; s3 wall light and shadow colour; s4 lamp position from cast shadows; s5 face light angles, cable shadow; simcam/cal/test simulated camera, its calibration and the learned filter; real/real2 independent check against the phone photo; final output. s3, s4, s5 and real2 re-use the first part of earlier scripts.
