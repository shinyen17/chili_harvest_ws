# chili_harvest_ws

Chili ripeness detection + stem cutting on the cocoabot arm, with a web console.
Overlay on top of cocoabot_ws.

## Fresh install (replacing an old copy)

    # 1. keep your models OUTSIDE the workspace so reinstalling never deletes them
    mkdir -p ~/chili_models
    cp ~/workspaces/chili_harvest_ws/src/chili_harvest/models/*.pt ~/chili_models/   # if the old copy exists

    # 2. replace the workspace
    cd ~/workspaces
    rm -rf chili_harvest_ws
    unzip ~/Downloads/chili_harvest_ws.zip

    # 3. build
    source /opt/ros/humble/setup.bash
    source ~/workspaces/cocoabot_ws/install/setup.bash
    cd ~/workspaces/chili_harvest_ws
    colcon build --symlink-install --packages-select chili_harvest
    source install/setup.bash

Models are looked up in src/chili_harvest/models/ first, then ~/chili_models/.
Expected names: chili_ripeness.pt (ripeness detector), chili_stem_seg.pt (chili + stem
segmentation). If your ripe class is not called "ripe", set ripe_classes in
src/chili_harvest/config/chili_params.yaml.

## Run with the web console (recommended)

    cd ~/workspaces/chili_harvest_ws
    ros2 launch chili_harvest chili_console.launch.py

Open http://localhost:8080 and press "Start everything" (camera auto-setup, arm,
detection, controller), then "Start harvesting". The arm stays in dry run until you
switch to Live. To open the console from a laptop or phone on the same network:
`ros2 launch chili_harvest chili_console.launch.py host:=0.0.0.0`, then
http://<robot-pc-ip>:8080. Anyone on that network can then control the arm.

## Run in terminals (without the console)

    1) ros2 launch orbbec_camera astra.launch.xml              # + your depth_format fix if needed
    2) ros2 launch chili_harvest chili_robot.launch.py
    3) ros2 launch chili_harvest chili_harvest.launch.py       # dry run by default
    4) ros2 service call /chili/enable std_srvs/srv/SetBool "{data: true}"

## False detections (hands, table legs)

Every ripeness box must pass five checks before it counts:
1. size: not tiny, not filling the frame (max_box_frac)
2. both models agree: the segmentation model also sees a chili there (require_seg_match)
3. colour: enough vivid red / orange / green pixels (color_check, min_color_fraction)
4. shape: elongated like a chili (min_elongation)
5. seen in 3 of the last 5 frames (confirm_frames, confirm_window)
Rejected objects show as grey dashed boxes labelled "not a chili". Tune live under
"Detection settings" in the console. The lasting fix is to add 50-100 photos of hands,
table legs and lab background (no labels) to the training set and retrain.

## Topics and services
    /chili/harvest_target     PointStamped (base_link), nearest confirmed ripe chili
    /chili/detections         String JSON: label, conf, box, status, reason, cut point
    /chili/stats              String JSON: counts, fps, inference ms, latency ms, settings
    /chili/debug_image        Image: boxes, masks, labels, confidence, cut point
    /chili/harvest_status     String: controller step
    /chili/controller_status  String JSON for the console
    /chili/enable (SetBool)  /chili/stop (Trigger)  /chili/go_scan (Trigger)  /chili/set_dry_run (SetBool)
Logs: ~/chili_harvest_logs/ (cycles.csv, console_state.json, one .log per program)

## Unit tests (no ROS needed)
    cd src/chili_harvest && python3 -m pytest test
