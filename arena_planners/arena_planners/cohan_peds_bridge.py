"""Bridge arena_peds -> cohan_msgs/TrackedAgents for CoHAN's hateb planner."""

from __future__ import annotations

import math

import numpy as np
import rclpy
import rclpy.duration
import rclpy.time
import tf2_ros
from arena_people_msgs.msg import PedestrianFrame
from arena_rclpy_mixins.params import Param, declare
from arena_rclpy_mixins.spin import spin_node
from cohan_msgs.msg import AgentType, TrackedAgent, TrackedAgents, TrackedSegment, TrackedSegmentType
from geometry_msgs.msg import PoseStamped, PoseWithCovariance, TransformStamped, Twist, TwistWithCovariance
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from tf2_geometry_msgs import do_transform_pose_stamped

_MOVING_THRESHOLD: float = 0.1


def _rotate_twist_by_tf(
    twist: Twist,
    tf: TransformStamped,
) -> TwistWithCovariance:
    q = tf.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w

    def _rotate(vx: float, vy: float, vz: float) -> tuple[float, float, float]:
        # Rodrigues: v' = v + 2w*(q x v) + 2*(q x (q x v))
        cx = y * vz - z * vy
        cy = z * vx - x * vz
        cz = x * vy - y * vx
        return (
            vx + 2.0 * (w * cx + y * cz - z * cy),
            vy + 2.0 * (w * cy + z * cx - x * cz),
            vz + 2.0 * (w * cz + x * cy - y * cx),
        )

    out = TwistWithCovariance()
    out.twist.linear.x, out.twist.linear.y, out.twist.linear.z = _rotate(twist.linear.x, twist.linear.y, twist.linear.z)
    out.twist.angular.x, out.twist.angular.y, out.twist.angular.z = _rotate(
        twist.angular.x, twist.angular.y, twist.angular.z
    )
    return out


class CohanPedsBridge(Node):
    def __init__(self) -> None:
        super().__init__("cohan_peds_bridge")

        self._target_frame = declare(
            self, Param[str]("target_frame", "map", "Frame the pedestrian poses are transformed into.")
        ).value
        self._source_frame_fallback = declare(
            self,
            Param[str](
                "source_frame_fallback",
                "map",
                "Source frame used when a pedestrians message header has an empty frame_id.",
            ),
        ).value

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        self._latest: PedestrianFrame | None = None

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(PedestrianFrame, "arena_peds", self._on_peds, qos)
        self._pub = self.create_publisher(TrackedAgents, "tracked_agents", qos)
        self.create_timer(0.1, self._publish)

    def _on_peds(self, msg: PedestrianFrame) -> None:
        self._latest = msg

    def _publish(self) -> None:
        if self._latest is None:
            return

        msg = self._latest
        source_frame = msg.header.frame_id or self._source_frame_fallback
        stamp = msg.header.stamp

        try:
            tf = self._tf_buffer.lookup_transform(
                self._target_frame,
                source_frame,
                rclpy.time.Time.from_msg(stamp),
                timeout=rclpy.duration.Duration(seconds=0.0),
            )
        except Exception as exc:
            self.get_logger().warning(
                f"TF lookup {source_frame!r} -> {self._target_frame!r} failed: {exc}",
                throttle_duration_sec=2.0,
            )
            return

        n = len(msg.id)
        position = np.frombuffer(msg.position, dtype=np.float64).reshape(n, 3)
        orientation = np.frombuffer(msg.orientation, dtype=np.float64).reshape(n, 4)
        linear = np.frombuffer(msg.linear, dtype=np.float64).reshape(n, 3)
        angular = np.frombuffer(msg.angular, dtype=np.float64).reshape(n, 3)
        names = list(msg.name)

        agents: list[TrackedAgent] = []
        for i in range(n):
            ps = PoseStamped()
            ps.header.frame_id = source_frame
            ps.header.stamp = stamp
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = position[i].tolist()
            q = ps.pose.orientation
            q.x, q.y, q.z, q.w = orientation[i].tolist()

            transformed_ps = do_transform_pose_stamped(ps, tf)

            twist = Twist()
            twist.linear.x, twist.linear.y, twist.linear.z = linear[i].tolist()
            twist.angular.x, twist.angular.y, twist.angular.z = angular[i].tolist()

            speed = math.hypot(twist.linear.x, twist.linear.y)
            state = TrackedAgent.MOVING if speed > _MOVING_THRESHOLD else TrackedAgent.STATIC

            seg = TrackedSegment()
            seg.type = TrackedSegmentType.TORSO
            seg.pose = PoseWithCovariance()
            seg.pose.pose = transformed_ps.pose
            seg.twist = _rotate_twist_by_tf(twist, tf)

            agent = TrackedAgent()
            agent.track_id = msg.id[i]
            agent.type = AgentType.HUMAN
            agent.name = names[i]
            agent.state = state
            agent.segments = [seg]
            agents.append(agent)

        out = TrackedAgents()
        out.header.stamp = stamp
        out.header.frame_id = self._target_frame
        out.agents = agents
        self._pub.publish(out)


def main() -> None:
    rclpy.init()
    node = CohanPedsBridge()
    try:
        spin_node(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
