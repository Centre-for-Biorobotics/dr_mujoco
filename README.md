# DRmujoco
ROS2-Mujoco simulator for differential drive robot for IAS0220 at taltech.

This repository should be excutable as one independent simulator. Any other components put on different repository. 

The documentation page is here: https://hmmt.ee/dr_mujoco/

## Major update and note comparing to Gazebo ver. 

**URDF syntax**

Mujoco require the specific syntax for robot modeling. It is almost same as URDF in Gazebo, but bit different. 

Ref. https://mujoco.readthedocs.io/en/stable/modeling.html

**Dynamics and low-level Control**
In gazebo, we were using plugin for low-layer wheel control implementation. In mujoco, we implement low-level controller as scratch (typical wheel-size and gap model base) but dynamics are calculated by mujoco physics engine.

The bridge reads the radius from the first size value of the cylinder named
`left_wheel_geom` in your robot XML. For a 36 mm wheel radius, use
`name="left_wheel_geom" type="cylinder" size="0.036 0.004"` on the wheel geom
(the second value is the half-width). Check for `Wheel Radius=0.0360` at startup.
If the bridge reports a missing model component, check the
[required names](https://hmmt.ee/dr_mujoco/make_robot_model/) in the XML passed
to the launch file.

**CMake**
Possibilities of some components switching to Cpp implementation due to the calculation speed, CMake is used for build system.
