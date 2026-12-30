"""Run with python -m unittest discover -s tests in the simulator environment."""

import logging
from types import SimpleNamespace
import unittest

import mujoco

from scripts.simulation import MujocoRosBridge


class HeadlessBridge(MujocoRosBridge):
    """Exercise the bridge's parameter lookup without a viewer or ROS graph."""

    def __init__(self, xml):
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.left_wheel_actuator_id = self.model.actuator(self.LEFT_WHEEL_ACTUATOR).id
        self.right_wheel_actuator_id = self.model.actuator(self.RIGHT_WHEEL_ACTUATOR).id

    def get_logger(self):
        return logging.getLogger(__name__)


ROBOT = """
<mujoco>
  <worldbody>
    <body name="left_wheel" pos="0 .1 0">
      <joint name="base_to_left_wheel"/>
      <geom name="left_wheel_geom" type="cylinder" size=".036 .004"/>
    </body>
    <body name="right_wheel" pos="0 -.1 0">
      <joint name="base_to_right_wheel"/>
      <geom type="cylinder" size=".036 .004"/>
    </body>
    <body name="head">
      <geom name="head_geom" type="box" size=".015 .015 .015"/>
    </body>
  </worldbody>
  <actuator>
    <velocity name="left_wheel_vel" joint="base_to_left_wheel"/>
    <velocity name="right_wheel_vel" joint="base_to_right_wheel"/>
  </actuator>
</mujoco>
"""


class WheelParametersTest(unittest.TestCase):
    def test_wheel_radius_comes_from_the_model(self):
        for radius in (0.036, 0.05):
            with self.subTest(radius=radius):
                bridge = HeadlessBridge(ROBOT.replace('.036', str(radius)))
                bridge._get_model_parameters()
                self.assertAlmostEqual(bridge.wheel_radius, radius)
                self.assertAlmostEqual(bridge.wheel_base, 0.2)
                self.assertEqual((bridge.left_wheel_qpos_id, bridge.right_wheel_qpos_id), (0, 1))
                bridge.cmd_vel_callback(SimpleNamespace(
                    linear=SimpleNamespace(x=0.36), angular=SimpleNamespace(z=0.0)
                ))
                self.assertAlmostEqual(bridge.data.ctrl[0], 0.36 / radius)
                self.assertAlmostEqual(bridge.data.ctrl[1], -0.36 / radius)

    def test_a_missing_name_must_not_select_the_last_entry(self):
        for name in ('left_wheel_geom', 'left_wheel', 'right_wheel',
                     'base_to_left_wheel', 'base_to_right_wheel'):
            with self.subTest(name=name):
                xml = ROBOT.replace(f'name="{name}"', f'name="{name}_other"')
                # Keep the actuator reference valid so MuJoCo can compile the fixture.
                xml = xml.replace(f'joint="{name}"', f'joint="{name}_other"')
                bridge = HeadlessBridge(xml)
                with self.assertRaisesRegex(RuntimeError, name):
                    bridge._get_model_parameters()
