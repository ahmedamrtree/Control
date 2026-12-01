#!/usr/bin/python3

import rclpy
import serial

from rclpy.node import Node
from custom_interfaces.msg import Bno
from bno.MPU_euler_rv import (
    get_quaternion,
    fixed_euler,
    error_quaternion,
    imu_status,
    close_imu,
    get_rv_readings
)

# from bno.OAK_euler_rv import (
#     get_quaternion,
#     fixed_euler,
#     error_quaternion,
#     imu_status,
#     close_imu,
# )

DEFAULT_RATE_HZ = 50.0    # poll, publish, and log rate


class BNO_Node(Node):

    def __init__(self):
        super().__init__("BNO_Node")

        self.get_logger().info("BNO Node has started")

        # Rate of the timer that reads, publishes, and logs (default 50 Hz)
        self.declare_parameter("publish_rate_hz", DEFAULT_RATE_HZ)
        rate = self.get_parameter("publish_rate_hz").get_parameter_value().double_value
        if rate <= 0.0:
            rate = DEFAULT_RATE_HZ
        self.period = 1.0 / rate
        self.get_logger().info(f"Running at {rate:.1f} Hz")

        self.setpoint = None   # set from the first valid sample

        self.pub = self.create_publisher(Bno, "/BNO_to_main", 10)
        self.create_timer(self.period, self.OAK_get)

    def OAK_get(self):
        # Catch serial errors (port missing, unplugged) so the node stays alive
        try:
            q = get_quaternion()
        except serial.SerialException as e:
            self.get_logger().error(f"Serial error: {e}", throttle_duration_sec=2.0)
            return

        # No sample yet (e.g. Arduino still calibrating): skip this cycle
        if q is None:
            self.get_logger().info(
                f"Waiting for BNO data. Arduino: {imu_status()}",
                throttle_duration_sec=1.0)
            return

        # Publish absolute orientation at the timer rate
        pitch, yaw, roll = fixed_euler(q)
        

        msg = Bno()
        msg.calibration = [0, 0, 0, 0]
        msg.pitch = pitch
        msg.roll = roll
        msg.yaw = yaw
        self.pub.publish(msg)

        # Capture the setpoint from the first sample after calibration
        if self.setpoint is None:
            self.setpoint = q.copy()
            self.get_logger().info("Setpoint captured from current orientation.")

        # Error from the setpoint, in the same slots as the published message:
        # pitch (X), yaw (Y), roll (Z, the middle angle that squeezes at +/-90)
        err_pitch, err_yaw, err_roll = fixed_euler(error_quaternion(self.setpoint, q))
        self.get_logger().info(
            f"Error  pitch: {err_pitch:+7.1f}  yaw: {err_yaw:+7.1f}  roll: {err_roll:+7.1f} deg")


def main():
    rclpy.init()
    node = BNO_Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        close_imu()          # release the serial port on shutdown
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()