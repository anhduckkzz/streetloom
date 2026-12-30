"""The sensors of nine well-known driving datasets and benchmarks, ready to use.

    env = streetloom.make(rig="nuscenes")                                  # its cameras, LiDAR and radars, in the original sizes
    env = streetloom.make(rig="waymo", rig_scale=.5, lidar=None)           # pictures half as wide and high, no LiDAR
    streetloom.rig("argoverse2", scale=.5)                                 # the same as a dict: cameras, lidar, radar; change what you like, then make(**it)

Every sensor has a `label`, its name in the dataset, in the order of the images: [c["label"] for c in env.camera_list], and so for env.lidars and env.radars.
Places and angles are those of one real car of each dataset; others of the same fleet differ by centimetres and tenths of a degree. The rear axles are put on top of each other,
because that is where the datasets have their origin, so sensors of longer cars stand out in front of the simulator's car, which none of the sensors sees.

What is not like the original: every sensor measures at every step of the simulator, whatever its rate (RATES has the real ones); pictures are taken at one instant instead of row by row; of the lens
distortion the radial part is kept (Waymo, whose lenses hardly distort, and Argoverse 2, nuScenes and the front of KITTI-360, whose pictures are published without distortion, have none). A radar gives as many points as the real one can report at most, not only those of a tracker. APPROXIMATE names what had to be estimated.
"""
import numpy as np

AXLE = -1.4  # from the middle of the simulator's car to its rear axle
RIGS = {  # cameras: label, x, y, z (from the road under the rear axle), yaw, pitch, roll, width, height, focal length, centre, coefficients (four: Kannala-Brandt, a fifth is the full view in degrees); other sensors end with the model
    "nuplan": """
        CAM_F0 1.67 -.026 1.961 .16 -1.45 -.5 1920 1080 1545 960 560 -.356123 .172545 -.0523
        CAM_L0 1.646 .143 1.96 55.17 -.54 -.79 1920 1080 1545 960 560 -.356123 .172545 -.0523
        CAM_R0 1.626 -.162 1.965 -55.46 .4 .64 1920 1080 1545 960 560 -.356123 .172545 -.0523
        CAM_L1 1.301 .636 1.843 111.66 -1.03 .49 1920 1080 1545 960 560 -.356123 .172545 -.0523
        CAM_R1 1.28 -.613 1.848 -111.75 -.64 .84 1920 1080 1545 960 560 -.356123 .172545 -.0523
        CAM_L2 -.485 .543 1.825 140.95 -1.1 -.11 1920 1080 1545 960 560 -.356123 .172545 -.0523
        CAM_R2 -.498 -.505 1.83 -141.31 -.93 .87 1920 1080 1545 960 560 -.356123 .172545 -.0523
        CAM_B0 -.487 -.001 1.925 179.72 -.19 .41 1920 1080 1545 960 560 -.356123 .172545 -.0523
        LIDAR_TOP 1.05 0 2.15 0 0 0 pandar40p
        LIDAR_SIDE_LEFT 1.9 .95 1.75 0 0 0 pandar40p
        LIDAR_SIDE_RIGHT 1.9 -.95 1.75 0 0 0 pandar40p
        LIDAR_FRONT 4 0 .65 0 0 0 pandar20pa
        LIDAR_BACK -1.1 0 .65 180 0 0 pandar20pb
        """,
    "argoverse2": """
        ring_front_center 1.635 .003 1.698 .03 .04 .31 1550 2048 1776.04 777.99 1013.52
        ring_front_left 1.546 .204 1.694 44.94 -2.76 -.08 2048 1550 1687.53 1031.44 768.25
        ring_front_right 1.551 -.199 1.698 -44.97 -3 .08 2048 1550 1685.88 1028.01 766.16
        ring_side_left 1.306 .276 1.707 99.23 -2.76 -.16 2048 1550 1688.19 1027.72 765.54
        ring_side_right 1.306 -.279 1.696 -98.91 -2.99 -.44 2048 1550 1686.76 1028.96 764.85
        ring_rear_left 1.09 .126 1.719 153.07 -.12 .05 2048 1550 1683.94 1029.04 765.77
        ring_rear_right 1.101 -.127 1.715 -152.78 -.01 -.02 2048 1550 1689.24 1027.01 770.82
        stereo_front_left 1.625 .251 1.491 -.02 .03 .17 2048 1550 1689.59 1024.54 763.97
        stereo_front_right 1.631 -.248 1.49 .29 .26 .21 2048 1550 1690.52 1023.95 767.02
        up_lidar 1.35 0 1.94 -.58 0 0 vlp32c
        down_lidar 1.347 .005 1.825 -11.56 .02 179.94 vlp32c
        """,
    "waymo": """
        FRONT 1.539 -.024 2.116 -.26 .26 -.04 1920 1280 2060.14 975.6 630.85
        FRONT_LEFT 1.493 .092 2.115 44.28 -.89 -.3 1920 1280 2050.45 964.72 647.24
        FRONT_RIGHT 1.491 -.094 2.116 -44.78 -.17 .1 1920 1280 2059.36 954.9 649.79
        SIDE_LEFT 1.432 .111 2.115 88.91 -1.22 -.01 1920 886 2062.89 984.61 243
        SIDE_RIGHT 1.429 -.112 2.116 -89.91 -.25 -.26 1920 886 2053.26 962.63 240.88
        TOP 1.43 0 2.184 0 0 0 waymo_top
        FRONT 4.07 0 .689 0 0 0 waymo_near
        SIDE_LEFT 3.245 1.025 .979 90 0 0 waymo_near
        SIDE_RIGHT 3.245 -1.025 .979 -92.21 -1.38 .17 waymo_near
        REAR -1.154 0 .466 180 0 0 waymo_near
        """,
    "ncore": """
        camera_front_wide_120fov 1.697 -.01 1.436 -.49 -.44 .16 1920 1080 925.54 957.85 537.03 -.041556 .067147 -.078103 .031954
        camera_front_tele_30fov 1.667 .074 1.444 -.87 .58 -.24 1920 1080 3687.25 966.88 548.34 .058972 -1.359812 23.217015 -149.221778
        camera_cross_left_120fov 2.473 .938 .918 66.08 -.91 -.29 1920 1080 921.98 965.8 546.78 -.020325 .015561 -.019557 .008122
        camera_cross_right_120fov 2.478 -.955 .929 -66.84 1.41 -.18 1920 1080 917.28 960.74 539.01 -.007381 -.01571 .017384 -.007039
        camera_rear_left_70fov 2.029 1.039 .885 151.68 -3.13 .67 1920 1080 1570.85 976.85 562.7 -.033948 .401794 -1.702209 2.126361
        camera_rear_right_70fov 2.008 -1.005 .896 -162.2 -1.21 .54 1920 1080 1560.63 970.96 549.94 .009383 .079462 -.582354 .775537
        camera_rear_tele_30fov .383 .3 1.434 179.32 -.6 -.27 1920 1080 3682.88 951.06 548.16 .231523 -8.797345 159.221568 -1036.335972
        lidar_top_360fov .304 .06 2.052 0 0 0 pandar128
        radar_front_center 4.255 -.11 .695 0 0 0 ars620
        radar_corner_front_left 3.928 .896 .683 60 0 0 srr
        radar_corner_front_right 3.928 -.896 .683 -60 0 0 srr
        radar_corner_rear_left -.907 .857 .528 135 0 0 srr
        radar_corner_rear_right -.907 -.857 .528 -135 0 0 srr
        """,
    "nuscenes": """
        CAM_FRONT 1.701 .016 1.511 .33 -.32 -.05 1600 900 1266.42 816.27 491.51
        CAM_FRONT_LEFT 1.524 .495 1.509 55.16 .14 .12 1600 900 1272.6 826.62 479.75
        CAM_FRONT_RIGHT 1.551 -.493 1.496 -56.41 -.78 .52 1600 900 1260.85 807.97 495.33
        CAM_BACK_LEFT 1.036 .485 1.591 108.6 -.92 -.22 1600 900 1256.74 792.11 492.78
        CAM_BACK_RIGHT 1.015 -.481 1.562 -110.81 -.93 .62 1600 900 1259.51 807.25 501.2
        CAM_BACK .028 .003 1.579 179.87 .96 .23 1600 900 809.22 829.22 481.78
        LIDAR_TOP .944 0 1.84 .12 -1.39 .34 hdl32_20hz
        RADAR_FRONT 3.412 0 .5 .2 0 0 ars408
        RADAR_FRONT_LEFT 2.422 .8 .78 88.36 0 0 ars408
        RADAR_FRONT_RIGHT 2.422 -.8 .77 -90.98 0 0 ars408
        RADAR_BACK_LEFT -.562 .628 .53 174.41 0 0 ars408
        RADAR_BACK_RIGHT -.562 -.618 .53 -176.11 0 0 ars408
        """,
    "kitti360": """
        image_00 1.525 .316 1.55 2.18 -5.83 .11 1408 376 552.55 682.05 238.77
        image_01 1.548 -.278 1.549 2.18 -5.83 .11 1408 376 552.55 682.05 238.77
        image_02 .676 .47 1.969 91.76 -.58 -.22 1400 1400 415.78 716.94 705.76 -.009754 .009984 -.002231 -.000325 180
        image_03 .652 -.426 1.975 -91.44 .04 .03 1400 1400 417.95 698.88 698.14 -.022873 .023363 -.006554 -2e-05 180
        velodyne .721 .021 1.736 -.33 -.6 -.17 hdl64
        sick .323 .014 1.67 0 90 0 lms200
        """,
    "pandaset": """
        front_camera .883 -.002 2.249 -1.57 -.71 -1.08 1920 1080 1970.01 970 483.3 -.495081 -.083949 .314173
        front_left_camera 1.567 .622 1.974 55.93 -.26 .84 1920 1080 929.84 972.18 508.01 -.165 .0099 .01
        front_right_camera 1.499 -.622 2.044 -59.62 .39 -.19 1920 1080 930.04 965.05 463.42 -.1614 -.0027 .0181
        left_camera .602 .543 2.019 89.72 .97 .46 1920 1080 930.45 991.69 541.61 -.1582 -.0266 .0449
        right_camera .6 -.688 1.993 -90.4 .85 -.75 1920 1080 922.55 945.06 517.58 -.1648 .0191 -9.7e-05
        back_camera -.219 .001 2.092 179.91 1.09 .17 1920 1080 933.47 896.47 507.36 -.1619 .0113 .0067
        main_pandar64 .84 0 2.288 0 0 0 pandar64
        front_gt 1.446 0 1.987 -2.46 1.29 .26 pandargt
        """,
    "pccr_r1": """
        BUMPER_FRONT 2.36 0 .68 0 0 0 1280 720 1004.6 640 360
        FENDER_FRONT_LEFT 1.23 .95 .78 43 0 0 1280 720 1004.6 640 360
        FENDER_FRONT_RIGHT 1.09 -.99 .72 -41 0 0 1280 720 1004.6 640 360
        SIDE_LEFT -.2 .78 1.4 90 0 0 1280 720 1004.6 640 360
        SIDE_RIGHT -.22 -.74 1.4 -90 0 0 1280 720 1004.6 640 360
        FENDER_BACK_LEFT -1.63 .99 .86 135 0 0 1280 720 1004.6 640 360
        FENDER_BACK_RIGHT -1.57 -.99 .84 -135 0 0 1280 720 1004.6 640 360
        BUMPER_BACK -2.44 0 .64 180 0 0 1280 720 1004.6 640 360
        LIDAR_TOP -.46 0 1.86 0 0 0 pccr
        """,
    "pccr_r9": """
        FRONT 3.98 0 1.2 0 0 0 1280 720 369.5 640 360
        FRONT_TOP 3.46 0 3.34 0 0 0 1280 720 834.06 640 360
        MIRROR_LEFT 3.36 1.52 2.12 65 0 0 1280 720 834.06 640 360
        MIRROR_RIGHT 3.32 -1.56 2.14 -67.5 0 0 1280 720 834.06 640 360
        FENDER_FRONT_LEFT 3.66 1.38 1.2 140.5 0 0 1280 720 834.06 640 360
        FENDER_FRONT_RIGHT 3.62 -1.4 1.2 -142.5 0 0 1280 720 834.06 640 360
        BACK_TOP 1.76 0 3.26 180 0 0 1280 720 834.06 640 360
        LIDAR_TOP 2.6 0 4.18 0 0 0 pccr
        """,
}
MIDDLE = ("pccr_r1", "pccr_r9")  # these are measured from the middle of the car
APPROXIMATE = {
    "nuplan": "places of all LiDARs; CAM_L1 and CAM_R1 are those of another car of the fleet than the rest, 1 to 3 cm off",
    "argoverse2": "height of the rear axle above the road (.30 m)",
    "waymo": "how far to the sides the four short-range LiDARs see",
    "ncore": "what the radars can do; LiDAR and radars are those of NVIDIA's reference car, cameras those of another car of the fleet",
    "nuscenes": "how the range of a radar falls between the angles of its data sheet",
    "kitti360": "what sick does with dark surfaces",
    "pandaset": "the beams of front_gt and whether it hangs below or above the big LiDAR",
}
RATES = {  # measurements per second in the dataset, for those who want to leave some out; the simulator makes 1 / dt of each, 20 unless told otherwise
    "nuplan": dict(cameras=10, lidar=20), "argoverse2": dict(cameras=20, lidar=10), "waymo": dict(cameras=10, lidar=10), "ncore": dict(cameras=30, lidar=10), "nuscenes": dict(cameras=12, lidar=20, radar=13), "kitti360": dict(cameras=10, lidar=10), "pandaset": dict(cameras=10, lidar=10),
}
from ._rangers import REAL as _REAL, REAL_RADAR as _REAL_RADAR
MODELS = {  # LiDARs: beams from their data sheets or from the datasets, columns of one turn at the rate of the dataset
    "hdl32_20hz": dict(beams=32, steps=1084, lower=-30.67, upper=10.67, range=100., reach=70., **{**_REAL, "divergence": (3., 1.2)}),
    "hdl64": dict(angles=[2. - i / 3 for i in range(32)] + [-8.83 - i / 2 for i in range(32)], steps=2048, range=120., reach=70., **_REAL),
    "vlp32c": dict(angles=[15, 10.333, 7, 4.667, 3.333, 2.333, 1.667, 1.333, 1, .667, .333, 0, -.333, -.667, -1, -1.333, -1.667, -2, -2.333, -2.667, -3, -3.333, -3.667, -4, -4.667, -5.333, -6.148, -7.254, -8.843, -11.31, -15.639, -25], aside=[1.4, -1.4, 1.4, -1.4, 1.4, -1.4, 4.2, 1.4, -1.4, -4.2, 4.2, 1.4, -1.4, -4.2, 4.2, 1.4, -1.4, -4.2, 4.2, 1.4, -1.4, -4.2, 4.2, 1.4, -1.4, -4.2, 1.4, -1.4, 1.4, -1.4, 1.4, -1.4], steps=1800, range=200., reach=120., **_REAL),
    "pandar40p": dict(angles=[15, 11, 8, 5, 3] + [2 - i / 3 for i in range(25)] + [-7 - i for i in range(8)] + [-19, -25], aside=[-1.042] * 6 + [3.125, -5.208, -1.042] * 8 + [-1.042] * 10, steps=900, range=200., reach=200., **_REAL),
    # these two turn all the way round, but the car hides half of it
    "pandar20pa": dict(beams=20, steps=450, lower=-25., upper=8., fov=180., range=200., reach=200., **_REAL),
    "pandar20pb": dict(beams=20, steps=450, lower=-19., upper=3., fov=180., range=200., reach=200., **_REAL),
    "pandar64": dict(angles=[14.87, 11.02, 8.05, 5.05, 3.03, 2.02, 1.85, 1.68, 1.51, 1.34, 1.17, 1, .83, .66, .5, .32, .16, -.01, -.18, -.35, -.52, -.69, -.86, -1.02, -1.2, -1.36, -1.53, -1.7, -1.87, -2.04, -2.21, -2.38, -2.55, -2.71, -2.88, -3.05, -3.22, -3.39, -3.56, -3.72, -3.9, -4.06, -4.23, -4.4, -4.57, -4.73, -4.9, -5.07, -5.24, -5.4, -5.58, -5.74, -5.91, -6.07, -7.07, -8.07, -9.07, -9.9, -11.04, -12.02, -12.99, -13.94, -18.9, -24.91], aside=[-1.042] * 6 + [1.042, 3.125, 5.208, -5.208, -3.125, -1.042] * 8 + [-1.042] * 10, steps=1800, range=200., reach=200., **_REAL),
    "pandar128": dict(angles=[14.45, 13.55, 13.03, 12.63, 12.12, 11.71, 11.19, 10.76, 10.26, 9.82, 9.31, 8.86, 8.35, 7.9, 7.39, 6.91, 6.43, 5.93, 5.45, 4.96, 4.47, 3.97, 3.46, 2.98, 2.47, 1.98, 1.87, 1.74, 1.6, 1.48, 1.35, 1.22, 1.09, .98, .86, .73, .6, .46, .35, .21, .09, -.02, -.16, -.28, -.41, -.56, -.67, -.81, -.93, -1.03, -1.17, -1.3, -1.43, -1.56, -1.69, -1.82, -1.93, -2.05, -2.19, -2.31, -2.44, -2.58, -2.69, -2.83, -2.95, -3.07, -3.2, -3.32, -3.45, -3.59, -3.7, -3.85, -3.96, -4.08, -4.23, -4.35, -4.48, -4.61, -4.73, -4.86, -4.97, -5.1, -5.25, -5.36, -5.49, -5.63, -5.75, -5.88, -6, -6.11, -6.65, -7.13, -7.66, -8.14, -8.67, -9.17, -9.68, -10.18, -10.68, -11.19, -11.69, -12.19, -12.69, -13.19, -13.68, -14.17, -14.67, -15.16, -15.65, -16.14, -16.63, -17.1, -17.6, -18.06, -18.54, -19.03, -19.5, -19.98, -20.43, -20.92, -21.36, -21.84, -22.27, -22.76, -23.19, -23.67, -24.08, -24.96], aside=[3.26, 3.26, 1.09, 3.27, 1.09, 3.27, 1.09, 3.28, 1.09, 3.28, 1.1, 3.29, 1.1, 3.29, 1.1, -1.1, 1.1, -1.1, -3.31, -1.11, -3.31, -1.11, -3.32, -1.11, -3.32, -1.11, 7.72, 5.54, 3.33, -3.33, 1.11, -5.54, -7.73, -1.12, 7.73, 5.54, 3.33, -3.34, 1.11, -5.55, -7.74, -1.12, 7.74, 5.55, 3.33, -3.34, 1.11, -5.56, -7.75, -1.12, 7.76, 5.56, 3.34, -3.35, 1.11, -5.56, -7.76, -1.12, 7.77, 5.57, 3.35, -3.35, 1.11, -5.57, -7.77, -1.12, 7.78, 5.58, 3.35, -3.36, 1.11, -5.58, -7.79, -1.13, 7.79, 5.59, 3.36, -3.36, 1.12, -5.59, -7.8, -1.13, 7.8, 5.6, 3.36, -3.37, 1.12, -5.6, -7.81, -1.13, -3.37, -1.13, -3.38, -1.13, -3.38, 3.38, -3.39, 3.39, 1.13, 3.39, 1.13, 3.4, 1.13, 3.4, 1.13, 3.41, 1.14, 3.41, 1.14, 3.42, 1.14, -1.14, 1.14, -1.14, -3.43, -1.14, -3.43, -1.14, -3.43, -1.15, -3.44, -1.15, -3.44, -1.15, -3.44, -1.15, -3.45, -3.45], steps=3600, range=200., reach=200., **_REAL),
    "pandargt": dict(beams=150, steps=600, lower=-10., upper=10., fov=60., range=300., reach=300., **_REAL),
    "waymo_top": dict(angles=[2.21, 2.05, 1.85, 1.68, 1.52, 1.36, 1.2, 1.03, .84, .69, .51, .35, .19, .03, -.15, -.31, -.49, -.64, -.81, -.96, -1.15, -1.31, -1.48, -1.66, -1.85, -2.04, -2.27, -2.48, -2.72, -2.96, -3.21, -3.47, -3.79, -4.05, -4.37, -4.68, -5, -5.31, -5.69, -6.05, -6.42, -6.78, -7.18, -7.57, -7.99, -8.41, -8.84, -9.27, -9.72, -10.17, -10.66, -11.13, -11.62, -12.11, -12.66, -13.17, -13.71, -14.24, -14.79, -15.33, -15.92, -16.51, -17.12, -17.72], steps=2650, range=75., reach=75., **_REAL),
    "waymo_near": dict(beams=200, steps=300, lower=-90., upper=30., fov=180., range=20., reach=20., **_REAL),
    "lms200": dict(angles=[0.], steps=181, fov=180., range=80., reach=10., **_REAL),  # one beam in the plane across the car, from the left over the top to the right; x of its points is up
    "pccr": dict(beams=32, steps=2172, lower=-30., upper=10., range=100.),
    # radars
    "ars408": dict(points=125, fov=120., tall=20., cone=[(9, 250), (10, 100), (45, 70), (60, 20)], range=250., reach=200., **_REAL_RADAR),
    "ars620": dict(points=300, fov=120., tall=20., range=250., reach=200., **_REAL_RADAR),
    "srr": dict(points=200, fov=150., tall=20., range=80., reach=60., **_REAL_RADAR),
}

def rig(name, scale=1.):
    """The sensors of rig `name` (one of RIGS) as a dict: cameras, lidar and radar, for `make`, `Env` or `Replay`. `scale`: pictures so many times as wide and high, with the same view."""
    if name not in RIGS: raise ValueError(f"unknown rig {name!r}; choose from {tuple(RIGS)}")
    if not scale > 0: raise ValueError("scale must be above 0")
    out = dict(cameras=[], lidar=[], radar=[]); axle = 0. if name in MIDDLE else AXLE
    for line in RIGS[name].strip().splitlines():
        label, *v = line.split(); at = dict(zip(("x", "y", "z", "yaw", "pitch", "roll"), map(float, v))); at["x"] = round(at["x"] + axle, 3); at["label"] = label
        if len(v) == 7: m = MODELS[v[6]]; out["radar" if "points" in m else "lidar"].append({**m, **at}); continue
        w, h = (max(2, round(float(a) * scale / 2) * 2) for a in v[6:8]); f, cx, cy, *k = map(float, v[8:]); sx, sy = w / float(v[6]), h / float(v[7]); cam = dict(at, width=w, height=h, focal=(f * sx, f * sy), center=(cx * sx, cy * sy), k=k)
        if sx == sy: cam["focal"] = f * sx
        full = k.pop() if len(k) == 5 else None
        if len(k) == 4: far = max(np.hypot((x - cx) / f, (y - cy) / f) for x in (0, float(v[6])) for y in (0, float(v[7]))); cam.update(lens="kannala_brandt", fov=full or _reach(k, far))
        else: cam["lens"] = "radial" if k else "pinhole"
        out["cameras"].append(cam)
    out["radar"] = out["radar"] or None; return out
def _reach(k, far):
    """Full angle that a Kannala-Brandt lens needs to fill a picture whose farthest corner is `far` focal lengths from the centre."""
    a = np.linspace(0, np.radians(110), 40000); r = a * (1 + a ** 2 * (k[0] + a ** 2 * (k[1] + a ** 2 * (k[2] + a ** 2 * k[3])))); n = int(np.argmax(np.diff(r) <= 0)) + 1 if (np.diff(r) <= 0).any() else len(r)
    return float(np.degrees(2 * np.interp(far * 1.001, r[:n], a[:n])))
