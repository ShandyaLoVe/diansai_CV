import cv2
import numpy as np
import math
import os
from collections import deque, Counter, defaultdict
import sys
from PyQt5.QtWidgets import QApplication, QWidget, QLabel, QPushButton, QTextEdit, QVBoxLayout, QHBoxLayout, \
    QGridLayout, QFrame
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap

# === 常量和设置 (Consolidated) ===
FOCAL_LENGTH_PX = 911
REAL_A4_LENGTH_M = 0.256  # A4纸长边 (m)，用于计算距离和比例尺
CAMERA_INDEX = 0  # 摄像头索引
DETECTION_BURST_FRAMES = 10

# 【新增】旋转正方形边长校正系数 (按角度区间) - 来自第一个脚本
ROTATION_CORRECTION_FACTORS = {
    "25_40": {"pos": 1.020, "neg": 0.940},  # 区间 [25, 40)
    "40_50": {"pos": 1.030, "neg": 0.930},  # 区间 [40, 50)
    "50_70": {"pos": 1.030, "neg": 0.900}  # 区间 [50, 70)
}

# 【新增】旋转正方形边长有效范围 (单位: 米) - 来自第一个脚本
MIN_VALID_LENGTH_M = 0.055  # 5.8 cm
MAX_VALID_LENGTH_M = 0.125  # 16.2 cm

# --- 数字检测相关参数 ---
TEMPLATE_FOLDER = r"/Users/Apple/Desktop/48x48_2"  # !!! 修改为你的模板路径
RECOGNITION_THRESHOLD = 350  # 互相关阈值


# === 【新增】旋转角度测量模块 (PnP Solver) - 来自第一个脚本 ===
class AngleSolver:
    def __init__(self, frame_width, frame_height):
        CALIB_ACTUAL_ANGLES = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 0, -5, -10, -15, -20, -25, -30,
                               -35, -40, -45, -50, -55, -60, -65]
        CALIB_RAW_MEASURE = [-18.12, 18.6, 17.45, 22.42, 25.7, 29.21, 34.3, 37.9, 43.9, 48.13, 52.9, 57.9, 62.5, 66.8,
                             -18.19, -19.6, -21.7, -25.68, -29.31, -32.96, -37.92, -41.81, -46.15, -51.36, -55.97,
                             -59.96, -65.54, -70.21]
        _raw = np.array(CALIB_RAW_MEASURE, dtype=float);
        _act = np.array(CALIB_ACTUAL_ANGLES, dtype=float)
        _idx_sort = np.argsort(_raw)
        self.calib_raw_sorted = _raw[_idx_sort];
        self.calib_actual_sorted = _act[_idx_sort]
        W, H = 0.210, 0.297
        self.obj_pts = np.array([[0.0, 0.0, 0.0], [W, 0.0, 0.0], [W, H, 0.0], [0.0, H, 0.0]], dtype=np.float32)
        self.dist_coeffs = np.zeros(5)
        self.camera_matrix = np.array(
            [[FOCAL_LENGTH_PX, 0, frame_width / 2], [0, FOCAL_LENGTH_PX, frame_height / 2], [0, 0, 1]],
            dtype=np.float64)

    def order_corners(self, pts):
        s = pts.sum(axis=1);
        diff = np.diff(pts, axis=1)
        ordered = np.zeros((4, 2), dtype=np.float32)
        ordered[0] = pts[np.argmin(s)];
        ordered[2] = pts[np.argmax(s)]
        ordered[1] = pts[np.argmin(diff)];
        ordered[3] = pts[np.argmax(diff)]
        return ordered

    def get_angle(self, outer_rect_contour):
        if outer_rect_contour is None or len(outer_rect_contour) != 4: return None
        pts4 = outer_rect_contour.reshape(-1, 2).astype(np.float32)
        ordered_pts = self.order_corners(pts4)
        ok, rvec, tvec = cv2.solvePnP(self.obj_pts, ordered_pts, self.camera_matrix, self.dist_coeffs,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            R, _ = cv2.Rodrigues(rvec)
            nx, ny, nz = R[:, 2]
            raw_yaw = math.degrees(math.atan2(nx, nz))
            return float(np.interp(raw_yaw, self.calib_raw_sorted, self.calib_actual_sorted))
        return None


# === 辅助函数 (原函数 + 新增函数) ===
def detect_circles(roi_gray, dp=1.2, minDist=30, param1=100, param2=50, minRadius=10, maxRadius=100):
    circles = cv2.HoughCircles(roi_gray, cv2.HOUGH_GRADIENT, dp, minDist,
                               param1=param1, param2=param2,
                               minRadius=minRadius, maxRadius=maxRadius)
    return np.uint16(np.around(circles[0, :])) if circles is not None else []


def detect_comprehensive_shapes(roi_edge, min_area=30, side_tol=0.08):
    contours, _ = cv2.findContours(roi_edge, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    detected_shapes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if not cv2.isContourConvex(approx):
            continue
        if len(approx) == 3:
            detected_shapes.append(('triangle', approx))
        elif len(approx) == 4:
            pts = approx.reshape(4, 2)
            edges = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]
            mean_edge = sum(edges) / 4
            if all(abs(e - mean_edge) / mean_edge < side_tol for e in edges):
                detected_shapes.append(('square', approx))
    return detected_shapes


def detect_squares(roi_edge, min_area=100, side_tol=0.05):
    squares = []
    contours, _ = cv2.findContours(roi_edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        pts = approx.reshape(4, 2)
        edges = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]
        mean_edge = sum(edges) / 4
        if all(abs(e - mean_edge) / mean_edge < side_tol for e in edges):
            squares.append({'approx': approx, 'area': area, 'mean_px': mean_edge})
    return squares


# ---------- 折叠正方形检测核心算法 (原函数) ----------
def calculate_vertex_angle_and_concavity(poly):
    """
    计算多边形每个顶点的内角和凹凸性。
    """
    vertex_properties = []
    num_vertices = len(poly)
    if num_vertices < 3:
        return []
    for i in range(num_vertices):
        p_prev = poly[(i - 1 + num_vertices) % num_vertices][0]
        p_curr = poly[i][0]
        p_next = poly[(i + 1) % num_vertices][0]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        dot_product = np.dot(v1, v2)
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        if norm_v1 == 0 or norm_v2 == 0:
            angle_deg = 180.0
        else:
            cosine_angle = np.clip(dot_product / (norm_v1 * norm_v2), -1.0, 1.0)
            angle_rad = math.acos(cosine_angle)
            angle_deg = math.degrees(angle_rad)
        cross_product_z = v1[0] * v2[1] - v1[1] * v2[0]
        if cross_product_z < 0:
            is_concave = True
            display_angle = 360 - angle_deg
        else:
            is_concave = False
            display_angle = angle_deg
        vertex_properties.append({
            'point': tuple(p_curr),
            'angle': display_angle,
            'is_concave': is_concave
        })
    return vertex_properties


def detect_min_complete_edge(gray_roi, min_contour_area=500):
    """
    检测ROI内主要轮廓的最短“完整边”（两端点均为外凸角）。
    """
    _, thresh = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < min_contour_area: return None
    epsilon = 0.01 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    vertex_properties = calculate_vertex_angle_and_concavity(approx)
    if not vertex_properties: return None
    complete_edges = []
    for i in range(len(vertex_properties)):
        p1_idx = i
        p2_idx = (i + 1) % len(vertex_properties)
        prop1 = vertex_properties[p1_idx]
        prop2 = vertex_properties[p2_idx]
        if not prop1['is_concave'] and not prop2['is_concave']:
            p1 = prop1['point']
            p2 = prop2['point']
            length = np.linalg.norm(np.array(p1) - np.array(p2))
            complete_edges.append({'p1': p1, 'p2': p2, 'length': length})
    if not complete_edges: return None
    min_edge = min(complete_edges, key=lambda x: x['length'])
    return {
        'p1': min_edge['p1'],
        'p2': min_edge['p2'],
        'length': min_edge['length'],
        'approx': approx
    }


# ---------- 黑框外部矩形定位 (原函数) ----------
def find_outer_rect(edged_img, gray_img):
    """
    基于黑框策略：先筛灰度均值 40~200 的矩形，再按面积降序取次大或最大
    """
    candidate_rects = []
    contours, _ = cv2.findContours(edged_img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        area = cv2.contourArea(approx)
        if area < 3000:
            continue
        mask = np.zeros(gray_img.shape, dtype=np.uint8)
        cv2.drawContours(mask, [approx], -1, 255, -1)
        mean_val = cv2.mean(gray_img, mask=mask)[0]
        if 40 < mean_val < 200:
            candidate_rects.append((area, approx))
    candidate_rects.sort(key=lambda x: x[0], reverse=True)
    if len(candidate_rects) >= 2:
        return candidate_rects[1][1]
    elif candidate_rects:
        return candidate_rects[0][1]
    return None


# --- 【新增】旋转正方形相关辅助函数 - 来自第一个脚本 ---
def find_target_quadrilateral_and_measure(roi_edge, pixel_to_meter_ratio, correction_factor):
    contours, _ = cv2.findContours(roi_edge, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None, None, None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours:
        if cv2.contourArea(cnt) < 500: break
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            rect = cv2.minAreaRect(approx)
            side_len_px = max(rect[1])
            side_len_m = side_len_px * pixel_to_meter_ratio * correction_factor
            return side_len_m, approx, cv2.boxPoints(rect)
    return None, None, None


def find_all_rotated_quads_and_measure(roi_edge, pixel_to_meter_ratio, correction_factor):
    all_quads = []
    contours, _ = cv2.findContours(roi_edge, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 500:  # 面积过滤
            continue

        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)

        # 使用与 'rotated_square' 模式相同的宽容检测逻辑
        if len(approx) == 4 and cv2.isContourConvex(approx):
            rect = cv2.minAreaRect(approx)
            side_len_px = max(rect[1])
            side_len_m = side_len_px * pixel_to_meter_ratio * correction_factor

            all_quads.append({
                'side_len_m': side_len_m,
                'approx': approx,
                'box_pts': cv2.boxPoints(rect),
                'area': area
            })

    return all_quads


# ---------- 数字模板 (原函数) ----------
def load_digit_templates_from_images(folder_path, size=(48, 48)):
    templates = {}
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"模板文件夹不存在: {folder_path}")
    for d in range(10):
        f = os.path.join(folder_path, f"number_{d}.png")
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"模板图像 {f} 未找到或无法读取")
        img = cv2.resize(img, size)
        _, binarized = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        templates[d] = binarized
    return templates


def recognize_digit_by_cross_correlation(input_img, templates):
    best_match, best_score = None, -np.inf
    if input_img is None or input_img.size == 0:
        return None, -np.inf
    for d, tpl in templates.items():
        resized = cv2.resize(input_img, (tpl.shape[1], tpl.shape[0]))
        img_norm = (resized - resized.mean()) / (resized.std() + 1e-6)
        tpl_norm = (tpl - tpl.mean()) / (tpl.std() + 1e-6)
        score = np.sum(img_norm * tpl_norm)
        if score > best_score:
            best_score, best_match = score, d
    return best_match, best_score


# === PyQt5 主应用 ===
class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("多功能形状与数字检测")

        try:
            self.digit_templates = load_digit_templates_from_images(TEMPLATE_FOLDER)
        except FileNotFoundError as e:
            self.init_ui_for_error(f"启动错误:\n{e}\n请检查模板文件夹路径是否正确。\n程序将在6秒后退出。")
            QTimer.singleShot(6000, self.close)
            return

        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            self.init_ui_for_error(f"无法打开摄像头索引 {CAMERA_INDEX}。");
            QTimer.singleShot(6000, self.close);
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 【新增】初始化角度求解器
        self.angle_solver = AngleSolver(self.frame_width, self.frame_height)

        self.init_ui()
        self.init_state()

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    # ---------- UI ----------
    def init_ui_for_error(self, msg):
        self.setWindowTitle("错误")
        lay = QVBoxLayout()
        lab = QLabel(msg)
        lab.setStyleSheet("font-size:16px;color:red;")
        lay.addWidget(lab)
        self.setLayout(lay)

    def init_ui(self):
        self.video_label = QLabel()
        self.video_label.setFixedSize(self.frame_width // 2, self.frame_height // 2)
        self.text_edit = QTextEdit();
        self.text_edit.setReadOnly(True)

        self.comprehensive_button = QPushButton("综合图像检测")
        self.comprehensive_button.clicked.connect(self.start_comprehensive_detection)
        self.square_button = QPushButton("不折叠最小正方形测量")
        self.square_button.clicked.connect(self.start_square_detection)
        self.folded_square_button = QPushButton("折叠正方形最小边长测量")
        self.folded_square_button.clicked.connect(self.start_folded_square_detection)
        # 【新增】增加新功能的按钮
        self.rotated_square_button = QPushButton("旋转正方形测量 (25°-70°)");
        self.rotated_square_button.clicked.connect(self.start_rotated_square_detection)
        self.rotated_min_square_button = QPushButton("旋转最小正方形测量");
        self.rotated_min_square_button.clicked.connect(self.start_rotated_min_square_detection)

        self.digit_scan_button = QPushButton("数字正方形检测 (模式切换)")
        self.digit_scan_button.setCheckable(True)
        self.digit_scan_button.clicked.connect(self.toggle_digit_detection)

        top_btns = QHBoxLayout()
        top_btns.addWidget(self.comprehensive_button)
        top_btns.addWidget(self.square_button)
        top_btns.addWidget(self.folded_square_button)
        # 【新增】将新按钮添加到布局
        top_btns.addWidget(self.rotated_square_button)
        top_btns.addWidget(self.rotated_min_square_button)

        self.digit_button_frame = QFrame()
        grid = QGridLayout(self.digit_button_frame)
        self.digit_buttons = {}
        for i in range(10):
            b = QPushButton(str(i));
            b.clicked.connect(self.on_digit_button_clicked)
            grid.addWidget(b, i // 5, i % 5)
            self.digit_buttons[i] = b

        layout = QVBoxLayout()
        layout.addWidget(self.video_label)
        layout.addWidget(self.text_edit)
        layout.addLayout(top_btns)
        layout.addWidget(self.digit_scan_button)
        layout.addWidget(self.digit_button_frame)
        self.setLayout(layout)

    # ---------- 状态 ----------
    def init_state(self):
        self.detection_mode = "idle"
        self.detection_frame_counter = 0

        self.burst_distance_queue = deque(maxlen=DETECTION_BURST_FRAMES)
        self.burst_triangle_len_queue = deque(maxlen=DETECTION_BURST_FRAMES)
        self.burst_circle_diam_queue = deque(maxlen=DETECTION_BURST_FRAMES)
        self.burst_square_len_queue = deque(maxlen=DETECTION_BURST_FRAMES)
        self.burst_folded_edge_queue = deque(maxlen=DETECTION_BURST_FRAMES)
        # 【新增】旋转模式的状态队列
        self.burst_rotated_len_queue = deque(maxlen=DETECTION_BURST_FRAMES);
        self.burst_rotated_angle_queue = deque(maxlen=DETECTION_BURST_FRAMES)

        self.final_result = {}

        self.digit_data_queues = defaultdict(
            lambda: {'measurements': deque(maxlen=DETECTION_BURST_FRAMES),
                     'distances': deque(maxlen=DETECTION_BURST_FRAMES)})
        self.last_seen_contours = {}
        self.final_digit_result = {}
        self.highlighted_digit = None
        if hasattr(self, 'digit_button_frame'):
            self.digit_button_frame.setEnabled(False)

    # ---------- 模式切换 ----------
    def _start_detection_burst(self, mode):
        if self.detection_mode == "idle":
            self.init_state()
            self.detection_mode = mode
            self.comprehensive_button.setEnabled(False)
            self.square_button.setEnabled(False)
            self.folded_square_button.setEnabled(False)
            # 【新增】禁用新按钮
            self.rotated_square_button.setEnabled(False)
            self.rotated_min_square_button.setEnabled(False)
            self.digit_scan_button.setEnabled(False)
            self.text_edit.setPlainText("正在采集中...")

    def start_comprehensive_detection(self):
        self._start_detection_burst("comprehensive")

    def start_square_detection(self):
        self._start_detection_burst("square")

    def start_folded_square_detection(self):
        self._start_detection_burst("folded_square")

    # 【新增】新功能的启动函数
    def start_rotated_square_detection(self):
        self._start_detection_burst("rotated_square")

    def start_rotated_min_square_detection(self):
        self._start_detection_burst("rotated_min_square")

    def toggle_digit_detection(self, checked):
        self.init_state()
        if checked:
            self.detection_mode = "digit_square"
            self.comprehensive_button.setEnabled(False)
            self.square_button.setEnabled(False)
            self.folded_square_button.setEnabled(False)
            # 【新增】禁用新按钮
            self.rotated_square_button.setEnabled(False)
            self.rotated_min_square_button.setEnabled(False)
            self.digit_button_frame.setEnabled(True)
            self.text_edit.setPlainText("数字检测模式已激活。\n请点击下方数字按钮查询并锁定结果。")
        else:
            self.detection_mode = "idle"
            self.comprehensive_button.setEnabled(True)
            self.square_button.setEnabled(True)
            self.folded_square_button.setEnabled(True)
            # 【新增】启用新按钮
            self.rotated_square_button.setEnabled(True)
            self.rotated_min_square_button.setEnabled(True)
            self.digit_button_frame.setEnabled(False)
            self.text_edit.clear()

    def on_digit_button_clicked(self):
        if self.detection_mode != "digit_square":
            return
        target_digit = int(self.sender().text())
        self.highlighted_digit = target_digit
        dq = self.digit_data_queues.get(target_digit)
        if dq and len(dq['measurements']) > 5:
            stable_len = np.median(dq['measurements'])
            stable_dist = np.median(dq['distances'])
            contour = self.last_seen_contours.get(target_digit)
            self.final_digit_result = {'measurement': stable_len,
                                       'distance': stable_dist,
                                       'contour': contour}
            self.text_edit.setPlainText(
                f"稳定结果 (已锁定):\n距离: {stable_dist:.3f} m\n"
                f"数字 {target_digit} 的正方形边长: {stable_len:.1f} mm")
        else:
            self.final_digit_result = {}
            self.text_edit.setPlainText("数据采集中或未识别到该数字，请对准后再试。")

    # ---------- 完成一次采集 ----------
    def finalize_detection(self, last_frame_shapes):
        self.final_result['distance'] = np.median(self.burst_distance_queue) if self.burst_distance_queue else None
        self.final_result['outer_rect'] = last_frame_shapes.get('outer_rect')

        mode = self.detection_mode

        if mode == "comprehensive":
            self.final_result['mode'] = "comprehensive"
            counts = {'Triangle': len(self.burst_triangle_len_queue),
                      'Square': len(self.burst_square_len_queue),
                      'Circle': len(self.burst_circle_diam_queue)}
            if any(counts.values()):
                dominant = max(counts, key=counts.get)
                self.final_result['shape_type'] = dominant
                q_map = {'Triangle': self.burst_triangle_len_queue,
                         'Square': self.burst_square_len_queue,
                         'Circle': self.burst_circle_diam_queue}
                self.final_result['measurement'] = np.median(q_map[dominant]) * 1000
                self.final_result['shapes_to_draw'] = last_frame_shapes.get('shapes', [])
                self.final_result['circles_to_draw'] = last_frame_shapes.get('circles', [])

        elif mode == "square":
            self.final_result['mode'] = "square"
            self.final_result['shape_type'] = '最小正方形'
            if self.burst_square_len_queue:
                self.final_result['measurement'] = min(self.burst_square_len_queue) * 1000
            self.final_result['all_squares_to_draw'] = last_frame_shapes.get('all_squares', [])
            self.final_result['min_square_to_draw'] = last_frame_shapes.get('min_square', None)

        elif mode == "folded_square":
            self.final_result['mode'] = "folded_square"
            self.final_result['shape_type'] = '折叠正方形最小边'
            if self.burst_folded_edge_queue:
                self.final_result['measurement'] = np.median(self.burst_folded_edge_queue) * 1000
            self.final_result['min_folded_edge_to_draw'] = last_frame_shapes.get('min_folded_edge', None)

        # 【新增】处理新功能的结果
        elif mode == "rotated_square":
            self.final_result['mode'] = "rotated_square";
            self.final_result['shape_type'] = '旋转正方形'
            if self.burst_rotated_len_queue: self.final_result['measurement'] = np.median(
                self.burst_rotated_len_queue) * 1000
            if self.burst_rotated_angle_queue: self.final_result['angle'] = np.median(self.burst_rotated_angle_queue)
            self.final_result['rotated_quad_to_draw'] = last_frame_shapes.get('rotated_quad');
            self.final_result['rotated_box_to_draw'] = last_frame_shapes.get('rotated_box')

        elif mode == "rotated_min_square":
            self.final_result['mode'] = "rotated_min_square";
            self.final_result['shape_type'] = '旋转最小正方形'
            if self.burst_rotated_len_queue: self.final_result['measurement'] = np.median(
                self.burst_rotated_len_queue) * 1000
            if self.burst_rotated_angle_queue: self.final_result['angle'] = np.median(self.burst_rotated_angle_queue)
            self.final_result['rotated_min_quad_to_draw'] = last_frame_shapes.get('rotated_min_quad');
            self.final_result['rotated_min_box_to_draw'] = last_frame_shapes.get('rotated_min_box')

        self.update_text_display()
        self.detection_mode = "idle"
        self.comprehensive_button.setEnabled(True)
        self.square_button.setEnabled(True)
        self.folded_square_button.setEnabled(True)
        # 【新增】启用新按钮
        self.rotated_square_button.setEnabled(True)
        self.rotated_min_square_button.setEnabled(True)
        self.digit_scan_button.setEnabled(True)

    def update_text_display(self):
        mode = self.final_result.get('mode')
        if not mode:
            self.text_edit.setPlainText("未检测到有效目标，请对准后重试。")
            return
        distance = self.final_result.get('distance')
        measurement = self.final_result.get('measurement')

        if distance is None or (measurement is None and mode not in ['rotated_square', 'rotated_min_square']) or (
                mode in ['rotated_square', 'rotated_min_square'] and (
                measurement is None or self.final_result.get('angle') is None)):
            self.text_edit.setPlainText("未检测到有效目标或测量数据无效，请对准后重试。");
            return

        if mode == "comprehensive":
            st = self.final_result.get('shape_type')
            cn_map = {'Triangle': '三角形', 'Square': '正方形', 'Circle': '圆形'}
            unit = {'Triangle': '平均边长', 'Square': '边长', 'Circle': '直径'}
            self.text_edit.setPlainText(
                f"检测模式: 综合检测\n主要形状: {cn_map.get(st, '')}\n"
                f"距离: {distance:.3f} m\n{unit.get(st, '尺寸')}: {measurement:.1f} mm")
        elif mode == "square":
            self.text_edit.setPlainText(
                f"检测模式: 最小正方形\n距离: {distance:.3f} m\n最小边长: {measurement:.1f} mm")
        elif mode == "folded_square":
            self.text_edit.setPlainText(
                f"检测模式: {self.final_result.get('shape_type', '')}\n"
                f"距离: {distance:.3f} m\n最小完整边长: {measurement:.1f} mm")

        # 【新增】显示新功能的结果
        elif mode == "rotated_square":
            self.text_edit.setPlainText(
                f"检测模式: {self.final_result.get('shape_type', '')}\n距离 D: {distance:.3f} m\n边长 x: {measurement:.1f} mm\n角度 θ: {self.final_result.get('angle'):+.2f}°")
        elif mode == "rotated_min_square":
            self.text_edit.setPlainText(
                f"检测模式: {self.final_result.get('shape_type', '')}\n距离 D: {distance:.3f} m\n边长 x: {measurement:.1f} mm\n角度 θ: {self.final_result.get('angle'):+.2f}°")

    # ---------- 核心帧循环 ----------
    def update_frame(self):
        ret, color_image = self.cap.read()
        if not ret:
            return
        display_image = color_image.copy()
        gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 50, 150)

        # ① 外部矩形定位
        outer_rect = None
        # 【新增】将新模式加入检测列表
        if self.detection_mode in ["comprehensive", "square", "folded_square", "rotated_square", "rotated_min_square"]:
            outer_rect = find_outer_rect(edged, gray)
        elif self.detection_mode == "digit_square":
            cnts, _ = cv2.findContours(edged, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            rects = []
            for c in cnts:
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.02 * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    a = cv2.contourArea(approx)
                    if a > 3000:
                        rects.append((a, approx))
            rects.sort(key=lambda x: x[0], reverse=True)
            outer_rect = rects[1][1] if len(rects) > 1 else (rects[0][1] if rects else None)

        # ② 若找到外部矩形，执行对应模式的检测
        if outer_rect is not None:
            pts = outer_rect.reshape(4, 2)
            pixel_length = max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[1] - pts[2]))
            if pixel_length > 0:
                distance = (FOCAL_LENGTH_PX * REAL_A4_LENGTH_M) / pixel_length
                pixel_to_meter = REAL_A4_LENGTH_M / pixel_length
                x_o, y_o, w_o, h_o = cv2.boundingRect(outer_rect)

                # 【新增】将新模式加入检测列表
                if self.detection_mode in ["comprehensive", "square", "folded_square", "rotated_square",
                                           "rotated_min_square"]:
                    self.burst_distance_queue.append(distance)
                    roi_gray = gray[y_o:y_o + h_o, x_o:x_o + w_o]
                    roi_edge = cv2.Canny(cv2.GaussianBlur(roi_gray, (5, 5), 0), 50, 150)
                    last_shapes = {'outer_rect': outer_rect}

                    if self.detection_mode == "comprehensive":
                        shapes = detect_comprehensive_shapes(roi_edge)
                        circles = detect_circles(roi_gray)
                        last_shapes['shapes'] = [(st, p + [x_o, y_o]) for st, p in shapes]
                        last_shapes['circles'] = [(c[0] + x_o, c[1] + y_o, c[2]) for c in circles]
                        for c in circles:
                            self.burst_circle_diam_queue.append((c[2] * 2 * 0.99) * pixel_to_meter)
                        for st, poly in shapes:
                            pts_poly = poly.reshape(-1, 2)
                            edges = [np.linalg.norm(pts_poly[i] - pts_poly[(i + 1) % len(pts_poly)]) for i in
                                     range(len(pts_poly))]
                            avg_len_m = (sum(edges) / len(edges)) * pixel_to_meter * 1.01 if edges else 0
                            if st == 'triangle':
                                self.burst_triangle_len_queue.append(avg_len_m)
                            elif st == 'square':
                                self.burst_square_len_queue.append(avg_len_m)

                    elif self.detection_mode == "square":
                        squares = detect_squares(roi_edge)
                        last_shapes['all_squares'] = [{'approx': s['approx'] + [x_o, y_o]} for s in squares]
                        if squares:
                            min_sq = min(squares, key=lambda s: s['area'])
                            self.burst_square_len_queue.append(min_sq['mean_px'] * pixel_to_meter * 1.035)
                            last_shapes['min_square'] = {'approx': min_sq['approx'] + [x_o, y_o]}

                    elif self.detection_mode == "folded_square":
                        result = detect_min_complete_edge(roi_gray)
                        if result:
                            edge_m = result['length'] * pixel_to_meter * 1.038
                            self.burst_folded_edge_queue.append(edge_m)
                            p1_global = tuple(np.array(result['p1']) + [x_o, y_o])
                            p2_global = tuple(np.array(result['p2']) + [x_o, y_o])
                            approx_global = result['approx'] + [x_o, y_o]
                            last_shapes['min_folded_edge'] = {'p1': p1_global, 'p2': p2_global, 'approx': approx_global}

                    # 【新增】新模式的检测逻辑
                    elif self.detection_mode == "rotated_square":
                        angle = self.angle_solver.get_angle(outer_rect)
                        correction = 1.0
                        if angle is not None:
                            self.burst_rotated_angle_queue.append(angle);
                            abs_angle = abs(angle)
                            if 25 <= abs_angle < 40:
                                key = "25_40"
                            elif 40 <= abs_angle < 50:
                                key = "40_50"
                            elif 50 <= abs_angle < 70:
                                key = "50_70"
                            else:
                                key = None
                            if key: correction = ROTATION_CORRECTION_FACTORS[key]["pos"] if angle > 0 else \
                                ROTATION_CORRECTION_FACTORS[key]["neg"]
                        side_len, quad_approx, box_pts = find_target_quadrilateral_and_measure(roi_edge, pixel_to_meter,
                                                                                               correction)
                        if side_len is not None and MIN_VALID_LENGTH_M <= side_len <= MAX_VALID_LENGTH_M:
                            self.burst_rotated_len_queue.append(side_len)
                            last_shapes['rotated_quad'] = quad_approx + [x_o, y_o];
                            last_shapes['rotated_box'] = box_pts + [x_o, y_o]

                    elif self.detection_mode == "rotated_min_square":
                        angle = self.angle_solver.get_angle(outer_rect)
                        correction = 1.0
                        if angle is not None:
                            self.burst_rotated_angle_queue.append(angle)
                            abs_angle = abs(angle)
                            if 25 <= abs_angle < 40:
                                key = "25_40"
                            elif 40 <= abs_angle < 50:
                                key = "40_50"
                            elif 50 <= abs_angle < 70:
                                key = "50_70"
                            else:
                                key = None
                            if key:
                                correction = ROTATION_CORRECTION_FACTORS[key]["pos"] if angle > 0 else ROTATION_CORRECTION_FACTORS[key]["neg"]
                        # Detect all rotated quadrilaterals and select the smallest by area
                        all_quads = find_all_rotated_quads_and_measure(roi_edge, pixel_to_meter, correction)
                        if all_quads:
                            min_quad = min(all_quads, key=lambda q: q['area'])
                            # Compute average pixel edge length from the detected box points
                            box_pts = min_quad['box_pts']
                            edges_px = [np.linalg.norm(box_pts[i] - box_pts[(i+1) % 4]) for i in range(4)]
                            avg_px = sum(edges_px) / 4
                            # Convert to meters using pixel_to_meter and correction factor
                            side_len_m = avg_px * pixel_to_meter * correction
                            # Filter by valid length range
                            if MIN_VALID_LENGTH_M <= side_len_m <= MAX_VALID_LENGTH_M:
                                self.burst_rotated_len_queue.append(side_len_m)
                                last_shapes['rotated_min_quad'] = min_quad['approx'] + [x_o, y_o]
                                last_shapes['rotated_min_box'] = min_quad['box_pts'] + [x_o, y_o]

                    self.detection_frame_counter += 1
                    if self.detection_frame_counter >= DETECTION_BURST_FRAMES:
                        self.finalize_detection(last_shapes)

                elif self.detection_mode == "digit_square":
                    roi_gray = gray[y_o:y_o + h_o, x_o:x_o + w_o]
                    roi_edge_inner = cv2.Canny(cv2.GaussianBlur(roi_gray, (5, 5), 0), 50, 150)
                    cnts_inner, _ = cv2.findContours(roi_edge_inner, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                    for c in cnts_inner:
                        peri = cv2.arcLength(c, True)
                        approx_c = cv2.approxPolyDP(c, 0.02 * peri, True)
                        if len(approx_c) == 4 and cv2.isContourConvex(approx_c):
                            if cv2.contourArea(approx_c) < 500: continue
                            pts_in = approx_c.reshape(4, 2)
                            edges_px = [np.linalg.norm(pts_in[i] - pts_in[(i + 1) % 4]) for i in range(4)]
                            avg_px = np.mean(edges_px)
                            bx, by, bw, bh = cv2.boundingRect(approx_c)
                            d_img = roi_gray[by:by + bh, bx:bx + bw]
                            d_img = cv2.resize(d_img, (48, 48))
                            _, th = cv2.threshold(d_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                            digit, score = recognize_digit_by_cross_correlation(th, self.digit_templates)
                            if score >= RECOGNITION_THRESHOLD:
                                side_mm = avg_px * pixel_to_meter * 1.025 * 1000
                                self.digit_data_queues[digit]['measurements'].append(side_mm)
                                self.digit_data_queues[digit]['distances'].append(distance)
                                self.last_seen_contours[digit] = approx_c + [x_o, y_o]

        # ③ 绘制
        if self.final_result.get('outer_rect') is not None:
            cv2.drawContours(display_image, [self.final_result['outer_rect']], -1, (0, 255, 0), 3)
            mode = self.final_result.get('mode')
            if mode == 'comprehensive':
                for st, poly_d in self.final_result.get('shapes_to_draw', []):
                    col = (0, 255, 255) if st == 'triangle' else (255, 165, 0)
                    cv2.drawContours(display_image, [poly_d], -1, col, 2)
                for c_d in self.final_result.get('circles_to_draw', []):
                    cv2.circle(display_image, (c_d[0], c_d[1]), c_d[2], (255, 0, 0), 2)
            elif mode == 'square':
                min_sq = self.final_result.get('min_square_to_draw')
                if min_sq:
                    cv2.drawContours(display_image, [min_sq['approx']], -1, (0, 255, 0), 3)
            elif mode == 'folded_square':
                edge_to_draw = self.final_result.get('min_folded_edge_to_draw')
                if edge_to_draw:
                    cv2.drawContours(display_image, [edge_to_draw['approx']], -1, (255, 0, 255), 1)
                    cv2.line(display_image, tuple(edge_to_draw['p1']), tuple(edge_to_draw['p2']), (0, 255, 255), 4)
            # 【新增】绘制新功能的结果
            elif mode == 'rotated_square':
                if self.final_result.get('rotated_quad_to_draw') is not None: cv2.drawContours(display_image, [
                    self.final_result['rotated_quad_to_draw']], -1, (255, 0, 0), 2)
                if self.final_result.get('rotated_box_to_draw') is not None: cv2.drawContours(display_image, [
                    np.int0(self.final_result['rotated_box_to_draw'])], 0, (0, 255, 255), 2)
            elif mode == 'rotated_min_square':
                if self.final_result.get('rotated_min_quad_to_draw') is not None: cv2.drawContours(display_image, [
                    self.final_result['rotated_min_quad_to_draw']], -1, (255, 0, 0), 2)
                if self.final_result.get('rotated_min_box_to_draw') is not None: cv2.drawContours(display_image, [
                    np.int0(self.final_result['rotated_min_box_to_draw'])], 0, (0, 255, 255), 2)

        if self.detection_mode == "digit_square":
            if outer_rect is not None:
                cv2.drawContours(display_image, [outer_rect], -1, (0, 255, 0), 2)
            if self.highlighted_digit is not None and self.final_digit_result:
                contour = self.final_digit_result.get('contour')
                if contour is not None:
                    cv2.drawContours(display_image, [contour], -1, (0, 255, 255), 3)
                    x, y, w, h = cv2.boundingRect(contour)
                    pos = (x, y - 10 if y > 10 else y + h + 20)
                    cv2.putText(display_image,
                                f"{self.highlighted_digit}: {self.final_digit_result['measurement']:.1f}mm",
                                pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        rgb = cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB)
        h, w, c = rgb.shape
        qt_img = QImage(rgb.data, w, h, c * w, QImage.Format_RGB888)
        self.video_label.setPixmap(
            QPixmap.fromImage(qt_img).scaled(self.video_label.size(), Qt.KeepAspectRatio))

    def closeEvent(self, e):
        if hasattr(self, 'timer'):
            self.timer.stop()
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        super().closeEvent(e)


# === main ===
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = App()
    if win.isEnabled():
        win.show()
        sys.exit(app.exec_())