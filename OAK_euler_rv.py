# ===================== FILE: OAK_euler_rv.py =====================
"""
Error viewer for an OAK-D camera with its built-in IMU, using the depthai v2 API.

The camera's IMU runs its rotation-vector (sensor fusion) report, which gives
the orientation quaternion [w, x, y, z]. This is an absolute orientation from
the on-board fusion, so yaw is referenced to the sensor's own calibration.

Euler angles use a body-frame order that moves with the sensor:
    R = Ry(yaw) * Rz(roll) * Rx(pitch)
Yaw is applied first, about the sensor's Y axis. Roll is applied second, about
the sensor's new Z axis. Pitch is applied last, about the sensor's new X axis.
So after a 90 deg yaw, a pitch is still reported as pitch.
The middle angle is roll. Roll squeezes toward +/-90 deg at gimbal lock,
and the warning fires when it gets large.

Two error readouts are shown side by side for the same error:

  Rotation vector: the error as one axis-angle rotation, in the setpoint's
                   body frame. Ignoring an axis removes the turn about that
                   axis before this readout is computed, using an exact
                   swing-twist decomposition. REMOVE_FIRST_TURN selects which
                   side of the error the turn is removed from:
                     True  (default): the turn about the axis was done first,
                                      in the body frame. qe = twist * swing.
                     False:           the turn about the axis was done last,
                                      in the body frame. qe = swing * twist.

  Euler error:     the full error in the setpoint's body frame, split into
                   pitch, roll, and yaw angles using the body-frame order above.
                   This readout does not use the ignore choice.

The error is:  qe = conj(q_set) * q_cur  (body frame)

UP arrow: set setpoint.   c: clear setpoint.   q: quit.

Use from another file:
    from OAK_euler_rv import get_euler_readings, get_rv_readings, get_quaternion, close_imu
    angles = get_euler_readings()  # [pitch, yaw, roll] in degrees, or None
    close_imu()                    # when you are finished

Requires the old depthai v2 library, for example:
    pip install depthai==2.24.0
Only one program can use the camera at a time, so stop any other depthai
program before running this.
"""
import curses
import math
import time
import numpy as np
import serial          # kept so BNO_Node's existing serial error handling still works
import depthai as dai


IMU_SENSOR_HZ = 100        # rotation-vector report rate from the camera IMU
TEMP_PERIOD_S = 1.0        # how often to read the chip temperature

REMOVE_FIRST_TURN = True   # see the module docstring
TWIST_MIN = 0.05           # below this, the twist about the axis is undefined
WARN_MID_DEG = 75.0        # warn when the Euler roll is this large

# Single source of truth for axis order and names: X = pitch, Y = yaw, Z = roll.
AXES = [
    ('X', 'pitch', np.array([1.0, 0.0, 0.0])),
    ('Y', 'yaw',   np.array([0.0, 1.0, 0.0])),
    ('Z', 'roll',  np.array([0.0, 0.0, 1.0])),
]
AXIS_VEC = {key: vec for key, _, vec in AXES}
AXIS_NAMES = {key: name for key, name, _ in AXES}

IGNORE_CHOICES = [
    ('X', 'Body X (pitch)'),
    ('Y', 'Body Y (yaw)'),
    ('Z', 'Body Z (roll)'),
    (None, 'None: report all errors'),
]
IGNORE_LABELS = dict(IGNORE_CHOICES)


# ---------- quaternion helpers, format [w, x, y, z] ----------
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def fmt_quat(q):
    return f"[{q[0]:+.4f}, {q[1]:+.4f}, {q[2]:+.4f}, {q[3]:+.4f}]"


# ---------- error, axis removal, rotation vector ----------
def error_quaternion(q_set, q_cur):
    """Rotation from the setpoint to the current orientation, in setpoint body frame.
    q_cur = q_set * qe."""
    qe = qmul(qconj(q_set), q_cur)
    qe = qe / np.linalg.norm(qe)
    if qe[0] < 0:                          # shorter rotation
        qe = -qe
    return qe


def remove_turn(qe, axis):
    """Remove the turn about `axis` from qe, leaving the swing.

    The twist is the rotation about `axis` alone:
        twist = normalize(w, (v . axis) * axis)
    Which side the twist sits on depends on the order of the body-frame turns
    (see REMOVE_FIRST_TURN).

    If w and the axis projection are both near zero, the twist is undefined
    (a pure ~180 deg turn perpendicular to `axis`), so nothing is removed.
    """
    w = qe[0]
    p = float(np.dot(qe[1:], axis))
    n = math.hypot(w, p)
    if n < TWIST_MIN:
        return qe.copy()
    twist = np.array([w, *(p * axis)]) / n

    if REMOVE_FIRST_TURN:
        swing = qmul(qconj(twist), qe)     # qe = twist * swing
    else:
        swing = qmul(qe, qconj(twist))     # qe = swing * twist

    swing = swing / np.linalg.norm(swing)
    if swing[0] < 0:
        swing = -swing
    return swing


def rotation_vector(q):
    """Rotation vector (radians) for a unit quaternion. Angle is in [0, pi]."""
    w, v = q[0], q[1:]
    if w < 0:
        w, v = -w, -v
    s = np.linalg.norm(v)
    angle = 2 * math.atan2(s, w)
    axis = v / s if s > 1e-9 else np.zeros(3)
    return angle * axis


def total_angle_deg(q):
    """Total rotation angle of a unit quaternion, in degrees (0 to 180)."""
    w = max(-1.0, min(1.0, abs(q[0])))
    return math.degrees(2 * math.acos(w))


# ---------- quaternion -> rotation matrix -> Euler ----------
def quat_to_matrix(q):
    """3x3 rotation matrix (list of rows) for a unit quaternion (w, x, y, z)."""
    w, x, y, z = q
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ]


def matrix_to_euler_yzx(R):
    """Angles in degrees for R = Ry(c) * Rz(b) * Rx(a).

    Read as body-frame turns: yaw (c) about Y first, roll (b) about the new Z,
    then pitch (a) about the new X. Returns (a, b, c) = (pitch, roll, yaw).
    b is the middle angle and reaches +/-90 deg at gimbal lock.
    """
    b = math.asin(max(-1.0, min(1.0, R[1][0])))    # middle: roll
    a = math.atan2(-R[1][2], R[1][1])              # last: pitch
    c = math.atan2(-R[2][0], R[0][0])              # first: yaw
    return tuple(math.degrees(v) for v in (a, b, c))


def fixed_euler(q):
    """Euler angles in degrees, returned as (pitch, yaw, roll).

    The order is yaw, roll, pitch in the sensor's moving body frame (see the
    module docstring). Roll is the middle angle, so gimbal lock shows up as
    roll approaching +/-90 deg.
    """
    pitch, roll, yaw = matrix_to_euler_yzx(quat_to_matrix(q))
    return pitch, yaw, roll


# ---------- orientation from the OAK-D camera IMU (depthai v2) ----------
class OakOrientation:
    def __init__(self, sensor_hz=IMU_SENSOR_HZ):
        self.q = np.array([1.0, 0.0, 0.0, 0.0])   # [w, x, y, z]
        self.accel = None
        self.gyro = None
        self.temp = None
        self.have_data = False
        self.status = "Connecting..."
        self._last_temp_t = 0.0
        self.queue = None
        self.device = None

        # Convert depthai open errors to serial.SerialException so BNO_Node's
        # existing error handling still works without changes.
        try:
            pipeline = dai.Pipeline()
            imu = pipeline.create(dai.node.IMU)
            xout = pipeline.create(dai.node.XLinkOut)
            xout.setStreamName("imu")

            imu.enableIMUSensor(dai.IMUSensor.ROTATION_VECTOR, sensor_hz)
            imu.setBatchReportThreshold(1)
            imu.setMaxBatchReports(10)
            imu.out.link(xout.input)

            self.device = dai.Device(pipeline)
            self.queue = self.device.getOutputQueue(name="imu", maxSize=50, blocking=False)
        except RuntimeError as e:
            raise serial.SerialException(f"Could not open OAK-D: {e}") from e

        self.status = "Running"

    def update(self):
        """Drain the IMU queue and keep only the newest rotation-vector sample,
        so a backlog never adds latency. Also refresh the chip temperature
        about once per second."""
        latest = None
        while True:
            msg = self.queue.tryGet()
            if msg is None:
                break
            latest = msg

        if latest is not None and latest.packets:
            rv = latest.packets[-1].rotationVector
            q = np.array([rv.real, rv.i, rv.j, rv.k], dtype=float)
            norm = np.linalg.norm(q)
            if norm > 1e-9:
                self.q = q / norm
                self.have_data = True

        now = time.time()
        if now - self._last_temp_t > TEMP_PERIOD_S:
            self._last_temp_t = now
            try:
                self.temp = self.device.getChipTemperature().average
            except Exception:
                pass

    def close(self):
        if self.device is not None:
            self.device.close()
            self.device = None


# ---------- shared IMU, created on first use ----------
_imu = None


def get_imu():
    """Return the shared OakOrientation, opening the camera on first call."""
    global _imu
    if _imu is None:
        _imu = OakOrientation()
    return _imu


def close_imu():
    """Close the shared IMU. Call once when you are finished with it."""
    global _imu
    if _imu is not None:
        _imu.close()
        _imu = None


def imu_has_data():
    """True once at least one valid sample has arrived."""
    imu = get_imu()
    imu.update()
    return imu.have_data


def imu_status():
    """Latest status text from the camera IMU."""
    return get_imu().status


def get_euler_readings():
    """Current orientation as [pitch, yaw, roll] Euler angles in degrees, or None.

    Returns None if the camera has not sent a sample yet. It never blocks, so
    it is safe to call from a ROS timer. Check for None and skip that cycle.

    Roll is the middle angle and squeezes toward +/-90 deg at gimbal lock.
    """
    imu = get_imu()
    imu.update()
    if not imu.have_data:
        return None
    pitch, yaw, roll = fixed_euler(imu.q)
    return [pitch, yaw, roll]


def get_rv_readings():
    """Current orientation as a rotation vector [x, y, z] in degrees, or None
    if no sample has arrived yet. Never blocks."""
    imu = get_imu()
    imu.update()
    if not imu.have_data:
        return None
    return list(np.degrees(rotation_vector(imu.q)))


def get_quaternion():
    """Current unit quaternion [w, x, y, z], or None if no sample has arrived yet.
    Never blocks."""
    imu = get_imu()
    imu.update()
    if not imu.have_data:
        return None
    return imu.q.copy()


# ---------- display ----------
def compute_lines(ignored, q_set, q_cur):
    qe = error_quaternion(q_set, q_cur)

    # Rotation vector readout (respects the ignore choice)
    axis = AXIS_VEC[ignored] if ignored is not None else None
    used = qe if axis is None else remove_turn(qe, axis)
    rv = np.degrees(rotation_vector(used))
    rv_total = np.linalg.norm(rv)
    rv_by_axis = {'X': rv[0], 'Y': rv[1], 'Z': rv[2]}

    # Euler readout (full error, body-frame order: yaw, roll, pitch)
    ex, ey, ez = fixed_euler(qe)
    euler = {'X': ex, 'Y': ey, 'Z': ez}

    lines = [
        f"Current quaternion  q_cur: {fmt_quat(q_cur)}",
        f"Setpoint quaternion q_set: {fmt_quat(q_set)}",
        f"Error quaternion    qe:    {fmt_quat(qe)}",
    ]
    if axis is not None:
        lines.append(f"Used quaternion (removed: {IGNORE_LABELS[ignored]}): {fmt_quat(used)}")
    lines.append("")
    lines.append(f"Total error: {rv_total:8.1f} deg (rotation vector)   "
                 f"total angle: {total_angle_deg(qe):8.1f} deg (full error)")
    lines.append(f"{'':<10}{'Rotation vector':<22}{'Euler body (full error)':<26}")

    # Rows in yaw, pitch, roll order
    row_order = [('Y', 'yaw'), ('X', 'pitch'), ('Z', 'roll')]
    for key, name in row_order:
        rv_s = "ignored" if key == ignored else f"{rv_by_axis[key]:+8.1f} deg"
        eu_s = f"{euler[key]:+8.1f} deg"
        lines.append(f"{name + ':':<10}{rv_s:<22}{eu_s:<26}")

    if abs(ez) > WARN_MID_DEG:
        lines.append("")
        lines.append(f"WARNING: Euler roll = {ez:+.0f} deg, near gimbal lock or a true 3-axis motion.")
    return lines


def safe_add(stdscr, y, text):
    try:
        stdscr.addstr(y, 0, text)
    except curses.error:
        pass   # terminal too small for this line


# ---------- terminal UI ----------
def run(stdscr, imu, ignored):
    curses.curs_set(0)
    stdscr.nodelay(True)
    setpoint = None

    while True:
        imu.update()
        key = stdscr.getch()
        if key == ord('q'):
            break
        if key == curses.KEY_UP and imu.have_data:
            setpoint = imu.q.copy()
        if key == ord('c'):
            setpoint = None

        stdscr.erase()
        safe_add(stdscr, 0, "UP: set setpoint    c: clear setpoint    q: quit")
        safe_add(stdscr, 1, "Method: OAK-D camera IMU rotation vector (depthai v2, sensor fusion)")
        safe_add(stdscr, 2, f"Ignoring (rotation vector only): {IGNORE_LABELS.get(ignored, 'none')}")

        if not imu.have_data:
            safe_add(stdscr, 4, f"Waiting for data... Camera: {imu.status}")
        else:
            temp_s = f"{imu.temp:.1f} C" if imu.temp is not None else "n/a"
            safe_add(stdscr, 3, f"Camera: {imu.status}   Temp: {temp_s}")
            if setpoint is None:
                safe_add(stdscr, 4, f"Current quaternion  q_cur: {fmt_quat(imu.q)}")
                safe_add(stdscr, 5, "No setpoint yet. Press UP.")
            else:
                for i, line in enumerate(compute_lines(ignored, setpoint, imu.q)):
                    safe_add(stdscr, 4 + i, line)

        stdscr.refresh()
        time.sleep(0.02)


def ask(title, options):
    print(title)
    for i, name in enumerate(options, 1):
        print(f"  {i}. {name}")
    while True:
        s = input("Choice: ").strip()
        if s.isdigit() and 1 <= int(s) <= len(options):
            return int(s) - 1
        print("Please enter a number from the list.")


if __name__ == "__main__":
    ignored = IGNORE_CHOICES[ask("Choose an axis to ignore (so it isn't reported):",
                                 [name for _, name in IGNORE_CHOICES])][0]

    try:
        imu = get_imu()
    except serial.SerialException as e:
        raise SystemExit(f"{e}\n"
                         "Check that the OAK-D is plugged in and no other program is using it.")
    try:
        curses.wrapper(run, imu, ignored)
    finally:
        close_imu()