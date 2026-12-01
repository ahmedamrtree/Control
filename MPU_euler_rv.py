"""
Error viewer for an MPU9250 with Madgwick fusion running on an Arduino.

The Arduino sends one line per sample over serial:
    w,x,y,z,ax,ay,az,gx,gy,gz,temp
where [w, x, y, z] is the Madgwick quaternion. It uses accel + gyro only
(no magnetometer), so yaw drifts over time and is not an absolute heading.

Axis labels:  X = pitch,  Y = roll,  Z = yaw

Euler angles use a body-frame order that moves with the sensor:
    R = Rz(yaw) * Ry(roll) * Rx(pitch)
Yaw is applied first, about the sensor's Z axis. Roll is applied second, about
the sensor's new Y axis. Pitch is applied last, about the sensor's new X axis.
Roll is the middle angle, so it squeezes toward +/-90 deg at gimbal lock,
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
    from MPU_euler_rv import get_euler_readings, get_rv_readings, get_quaternion, close_imu
    angles = get_euler_readings()  # [pitch, yaw, roll] in degrees, or None
    close_imu()                    # when you are finished

Close the Arduino Serial Monitor before running this, since only one program
can hold the serial port at a time.
"""
import curses
import math
import time
import numpy as np
import serial


PORT = "/dev/ttyACM0"      # Windows example: "COM6"
BAUD = 115200
SERIAL_TIMEOUT_S = 0.0     # non-blocking reads

REMOVE_FIRST_TURN = True   # see the module docstring
TWIST_MIN = 0.05           # below this, the twist about the axis is undefined
WARN_MID_DEG = 75.0        # warn when the Euler roll is this large

# Single source of truth for axis order and names: X = pitch, Y = roll, Z = yaw.
AXES = [
    ('X', 'pitch', np.array([1.0, 0.0, 0.0])),
    ('Y', 'roll',  np.array([0.0, 1.0, 0.0])),
    ('Z', 'yaw',   np.array([0.0, 0.0, 1.0])),
]
AXIS_VEC = {key: vec for key, _, vec in AXES}
AXIS_NAMES = {key: name for key, name, _ in AXES}

IGNORE_CHOICES = [
    ('X', 'Body X (pitch)'),
    ('Y', 'Body Y (roll)'),
    ('Z', 'Body Z (yaw)'),
    (None, 'None: report all errors'),
]
IGNORE_LABELS = dict(IGNORE_CHOICES)


# ---------- quaternion helpers, format [w, x, y, z] ----------
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2, # w3
        w1*x2 + x1*w2 + y1*z2 - z1*y2, # x3
        w1*y2 - x1*z2 + y1*w2 + z1*x2, # y3
        w1*z2 + x1*y2 - y1*x2 + z1*w2, # z3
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


def matrix_to_euler_zyx(R):
    """Angles in degrees for R = Rz(c) * Ry(b) * Rx(a).

    Read as body-frame turns: yaw (c) about Z first, roll (b) about the new Y,
    then pitch (a) about the new X. Returns (a, b, c) = (pitch, roll, yaw).
    b is the middle angle and reaches +/-90 deg at gimbal lock.
    """
    b = math.asin(max(-1.0, min(1.0, -R[2][0])))   # middle: roll (Y)
    a = math.atan2(R[2][1], R[2][2])               # last: pitch (X)
    c = math.atan2(R[1][0], R[0][0])               # first: yaw (Z)
    return tuple(math.degrees(v) for v in (a, b, c))


def fixed_euler(q):
    """Euler angles in degrees, returned as (pitch, yaw, roll).

    The order is yaw, roll, pitch in the sensor's moving body frame (see the
    module docstring). Roll is the middle angle, so gimbal lock shows up as
    roll approaching +/-90 deg.
    """
    pitch, roll, yaw = matrix_to_euler_zyx(quat_to_matrix(q))
    return pitch, yaw, roll


# ---------- orientation from the Arduino serial stream (MPU9250 + Madgwick) ----------
class MpuOrientation:
    def __init__(self, port=PORT, baud=BAUD):
        self.ser = serial.Serial(port, baud, timeout=SERIAL_TIMEOUT_S)
        self.buf = b""
        self.q = np.array([1.0, 0.0, 0.0, 0.0])   # [w, x, y, z]
        self.accel = None
        self.gyro = None
        self.temp = None
        self.have_data = False
        self.status = "Connecting..."

    def update(self):
        """Read whatever bytes are waiting and parse any complete lines.
        Only the newest sample is kept, so a backlog never adds latency."""
        n = self.ser.in_waiting
        if n:
            self.buf += self.ser.read(n)
        while b"\n" in self.buf:
            line, self.buf = self.buf.split(b"\n", 1)
            self._parse(line.decode("utf-8", errors="ignore").strip())
            
    def _parse(self, line):
        if not line:
            return
        if line.startswith("#"):
            self.status = line[1:].strip()
            return
        parts = line.split(",")
        if len(parts) != 11:
            return
        try:
            v = [float(p) for p in parts]
        except ValueError:
            return
        q = np.array(v[0:4])
        norm = np.linalg.norm(q)
        if norm < 1e-9:
            return
        self.q = q / norm
        self.accel = tuple(v[4:7])
        self.gyro = tuple(v[7:10])
        self.temp = v[10]
        self.have_data = True

    def close(self):
        self.ser.close()


# ---------- shared IMU, created on first use ----------
_imu = None


def get_imu():
    """Return the shared MpuOrientation, opening the serial port on first call."""
    global _imu
    if _imu is None:
        _imu = MpuOrientation()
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
    """Latest status text from the Arduino, e.g. 'Keep the board still...'."""
    return get_imu().status


def get_euler_readings():
    """Current orientation as [pitch, yaw, roll] Euler angles in degrees, or None.

    Returns None if the Arduino has not sent a sample yet (for example while it
    is measuring gyro bias). It never blocks and never raises for a slow Arduino,
    so it is safe to call from a ROS timer. Check for None and skip that cycle.

    Roll is the middle angle and squeezes toward +/-90 deg at gimbal lock.
    Yaw is not absolute and will drift over time.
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
    pitch_e, yaw_e, roll_e = fixed_euler(qe)
    euler = {'X': pitch_e, 'Y': roll_e, 'Z': yaw_e}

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
    row_order = [('Z', 'yaw'), ('X', 'pitch'), ('Y', 'roll')]
    for key, name in row_order:
        rv_s = "ignored" if key == ignored else f"{rv_by_axis[key]:+8.1f} deg"
        eu_s = f"{euler[key]:+8.1f} deg"
        lines.append(f"{name + ':':<10}{rv_s:<22}{eu_s:<26}")

    if abs(roll_e) > WARN_MID_DEG:
        lines.append("")
        lines.append(f"WARNING: Euler roll = {roll_e:+.0f} deg, near gimbal lock or a true 3-axis motion.")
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
        safe_add(stdscr, 1, "Method: Madgwick quaternion from Arduino (MPU9250, accel + gyro, no magnetometer)")
        safe_add(stdscr, 2, f"Ignoring (rotation vector only): {IGNORE_LABELS.get(ignored, 'none')}")

        if not imu.have_data:
            safe_add(stdscr, 4, f"Waiting for data... Arduino: {imu.status}")
        else:
            safe_add(stdscr, 3, f"Arduino: {imu.status}   Temp: {imu.temp:.1f} C")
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
        raise SystemExit(f"Could not open {PORT}: {e}\n"
                         "Close the Arduino Serial Monitor and check the PORT setting.")
    try:
        curses.wrapper(run, imu, ignored)
    finally:
        close_imu()