     ╭──────────────────────────────────────────────────────────────────────────────╮
     │ CITIC Dataset Structure and Content Analysis                                 │
     │                                                                              │
     │ Dataset Overview                                                             │
     │                                                                              │
     │ The CITIC-MTMC (Multi-Target Multi-Camera) dataset is an indoor people       │
     │ tracking dataset recorded at the CITIC research center, containing:          │
     │                                                                              │
     │ 1. Video Data                                                                │
     │                                                                              │
     │ - 3 capture sessions (capture1, capture2, capture3)                          │
     │ - 5 cameras per session:                                                     │
     │   - HallWide: Entrance hall wide view (1280x720, 10 FPS)                     │
     │   - HallSeg: Entrance hall segmented view (720x576, 25 FPS)                  │
     │   - PC: Passageway C (1920x1080, 12.5 FPS)                                   │
     │   - PF: Passageway F (1920x1080, 12.5 FPS)                                   │
     │   - Showroom: Showroom camera (1280x720, 10 FPS)                             │
     │ - All videos processed to 25 FPS with lens distortion correction             │
     │                                                                              │
     │ 2. Camera Configuration Data                                                 │
     │                                                                              │
     │ Location: /map_config/Node*.json                                             │
     │ Each camera configuration includes:                                          │
     │ - 3D position: Camera location in world coordinates (x, y, z meters)         │
     │ - Image dimensions: Resolution of video                                      │
     │ - Calibration parameters:                                                    │
     │   - Intrinsic matrix (3x3)                                                   │
     │   - Rotation vector (rvec)                                                   │
     │   - Translation vector (tvec)                                                │
     │   - Rotation-translation matrix (R_t_mat)                                    │
     │   - Visibility polygon: Area visible from camera                             │
     │   - Vanishing point                                                          │
     │                                                                              │
     │ 3. Ground Truth Data                                                         │
     │                                                                              │
     │ - Files: capture1_gt.mot.txt, capture2_gt.mot.txt, capture3_gt.mot.txt       │
     │ - Format: MOT15 CSV format                                                   │
     │   - <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <x>,│
     │  <y>, <z>                                                                    │
     │   - Bounding boxes are -1 (not annotated)                                    │
     │   - World coordinates (x, y, z) in meters are provided                       │
     │ - Generation method: Waypoint-based system with smartphone app               │
     │                                                                              │
     │ 4. Map and Layout Data                                                       │
     │                                                                              │
     │ - Floor plan: citic_map_765x405_cps.png (25 pixels per meter)                │
     │ - Room definitions: room_map.json containing:                                │
     │   - Room boundaries (PF, PC, SH/Showroom, HA/Hall, etc.)                     │
     │   - Door locations                                                           │
     │   - Entry/exit points                                                        │
     │ - SVG/PDF maps: Vector format floor plans                                    │
     │                                                                              │
     │ 5. Additional Data                                                           │
     │                                                                              │
     │ - BLE beacon data:                                                           │
     │   - 8 beacon positions in anchor_sensors_citic.json                          │
     │   - RSS measurements from 3 smartphones                                      │
     │   - Beacon scan reports for each capture                                     │
     │ - Path data: paths.csv - waypoint sequences with timestamps                  │
     │ - Time synchronization: timesyncs.csv                                        │
     │                                                                              │
     │ Key Findings for Integration:                                                │
     │                                                                              │
     │ 1. Coordinate system: Left-handed, meters, with detailed calibration matrices│
     │ 2. Frame rate: Standardized to 25 FPS across all cameras                     │
     │ 3. Coverage: Overlapping views between cameras (e.g., Hall area covered by   │
     │ both HallWide and HallSeg)                                                   │
     │ 4. Ground truth: Precise world coordinates available for validation          │
     │ 5. Building layout: Complete room and door definitions for spatial reasoning │
     │                                                                              │
     │ This dataset provides everything needed for multi-camera tracking: calibrated│
     │  cameras, ground truth trajectories, building layout, and even BLE proximity │
     │ data for sensor fusion.                                                      │
     │                                                                              │
     ╰──────────────────────────────────────────────────────────────────────────────╯