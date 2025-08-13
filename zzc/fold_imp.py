import cv2
import numpy as np
import math
from collections import deque

# ---------- 可调参数 ----------
FOCAL_LENGTH_PX       = 915   # 焦距(px)
REAL_A4_W_MM          = 210      # A4 短边(mm)
REAL_A4_H_MM          = 297      # A4 长边(mm)
CAMERA_INDEX          = 0

# 检测参数
BLUR_KERNEL           = (5, 5)   # 高斯模糊核大小
CANNY_THRESH1         = 20       # Canny 边缘检测低阈值
CANNY_THRESH2         = 100      # Canny 边缘检测高阈值
BINARY_THRESH         = 60       # 二值化阈值
MERGE_POINT_DIST      = 10        # 合并近点距离(px)
MIN_LINE_RATIO        = 0.20     # 新增：最短线段长度与黑边矩形长边的比例
LENGTH_TOLERANCE      = 4        # 分组时长度容差(px)
POLY_EPS_RATIO        = 0.01     # approxPolyDP 参数比例
ROI_SCALE             = 0.80     # 中心ROI占比
HISTORY_LENGTH        = 20       # 边长历史记录长度
AREA_MIN_THRESH       = 1000     # 最小轮廓面积阈值
DARKER_RING_OFFSET    = 15       # 环形掩码判暗度差值

# ---------- 固定计算 ----------
DST_H                 = 600
DST_W                 = int(DST_H / math.sqrt(2))
SCALE_MM_PER_PX       = REAL_A4_H_MM / DST_H  # mm/px

# ---------- 工具函数 ----------
def order_rect_corners(pts):
    rect = np.zeros((4,2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def merge_close_points(pts, threshold=MERGE_POINT_DIST):
    pts = pts.tolist(); merged = []
    while pts:
        base = pts.pop(0); cluster = [base]; rem = []
        for i, p in enumerate(pts):
            if np.linalg.norm(np.array(base) - np.array(p)) < threshold:
                cluster.append(p); rem.append(i)
        for i in sorted(rem, reverse=True): pts.pop(i)
        merged.append(np.mean(cluster, axis=0).astype(int))
    return np.array(merged)

def remove_duplicate_lines(lines):
    seen, uniq = set(), []
    for p1, p2 in lines:
        key = tuple(sorted([tuple(p1), tuple(p2)]))
        if key not in seen:
            seen.add(key); uniq.append((p1, p2))
    return uniq

def line_length(p1, p2):
    return np.linalg.norm(p1 - p2)

def is_similar_length(l1, l2, tol=LENGTH_TOLERANCE):
    return abs(l1 - l2) <= tol

# ---------- 滤波队列 ----------
edge_history = deque(maxlen=HISTORY_LENGTH)

# ---------- 主循环 ----------
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()
    if not ret: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)

    grad_x = cv2.Sobel(blur, cv2.CV_16S, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blur, cv2.CV_16S, 0, 1, ksize=3)
    abs_grad_x = cv2.convertScaleAbs(grad_x)
    abs_grad_y = cv2.convertScaleAbs(grad_y)
    grad = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)

    _, edged = cv2.threshold(grad, 50, 255, cv2.THRESH_BINARY)

    # 1. 检测 A4 黑框
    cnts, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outer, maxA = None, 0
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, POLY_EPS_RATIO*peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            A = cv2.contourArea(approx)
            if A < AREA_MIN_THRESH: continue
            mask_full = np.zeros_like(gray)
            cv2.drawContours(mask_full, [approx], -1, 255, -1)
            mask_in = cv2.erode(mask_full, np.ones((20,20), np.uint8))
            mask_ring = cv2.subtract(mask_full, mask_in)
            if cv2.mean(gray, mask=mask_ring)[0] + DARKER_RING_OFFSET < cv2.mean(gray, mask=mask_in)[0]:
                if A > maxA:
                    outer, maxA = approx.reshape(4,2), A

    disp = frame.copy()
    if outer is not None:
        # 2. 计算距离 d(mm)
        rect = order_rect_corners(outer.astype(np.float32))
        h1 = np.linalg.norm(rect[0] - rect[3])
        h2 = np.linalg.norm(rect[1] - rect[2])
        long_edge_px = (h1 + h2) / 2.0
        d_mm = REAL_A4_H_MM * FOCAL_LENGTH_PX / long_edge_px

        # 3. 透视校正
        dst = np.array([[0,0],[DST_W-1,0],[DST_W-1,DST_H-1],[0,DST_H-1]], np.float32)
        M = cv2.getPerspectiveTransform(rect, dst)
        warp = cv2.warpPerspective(gray, M, (DST_W, DST_H))

        # 4. ROI 提取
        h, w = warp.shape
        crop_x = int(w * (1 - ROI_SCALE) / 2)
        crop_y = int(h * (1 - ROI_SCALE) / 2)
        roi = warp[crop_y:h-crop_y, crop_x:w-crop_x]

        # 5. 黑色区域边缘检测
        _, bw = cv2.threshold(roi, BINARY_THRESH, 255, cv2.THRESH_BINARY_INV)
        e2 = cv2.Canny(bw, CANNY_THRESH1, CANNY_THRESH2)
        cnts2, _ = cv2.findContours(e2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 6. 提取直线段
        lines = []
        for c2 in cnts2:
            if len(c2) < 3: continue
            peri2 = cv2.arcLength(c2, True)
            approx2 = cv2.approxPolyDP(c2, POLY_EPS_RATIO*peri2, True).reshape(-1,2)
            pts = merge_close_points(approx2)
            for i in range(len(pts)):
                p1, p2 = pts[i], pts[(i+1)%len(pts)]
                if line_length(p1, p2) >= long_edge_px * MIN_LINE_RATIO:
                    lines.append((p1, p2))
        lines = remove_duplicate_lines(lines)

        # 7. 分组与最小边长滤波
        lens = [line_length(p1,p2) for p1,p2 in lines]
        groups, used = [], set()
        for i in range(len(lines)):
            if i in used: continue
            grp = [i]
            for j in range(i+1, len(lines)):
                if is_similar_length(lens[i], lens[j]): grp.append(j)
            if len(grp) >= 2:
                groups.append(grp); used |= set(grp)

        square_candidates = []
        for grp in groups:
            avg_px = np.mean([lens[i] for i in grp])
            edge_mm = avg_px * SCALE_MM_PER_PX
            square_candidates.append((grp, edge_mm))

        warp_color = cv2.cvtColor(warp, cv2.COLOR_GRAY2BGR)
        if square_candidates:
            best_grp, best_edge_mm = min(square_candidates, key=lambda x: x[1])
            edge_history.append(best_edge_mm)
            filtered_edge_mm = min(edge_history)
            # 绘制与标注
            for idx in best_grp:
                p1_roi, p2_roi = lines[idx]
                p1 = (int(p1_roi[0]+crop_x), int(p1_roi[1]+crop_y))
                p2 = (int(p2_roi[0]+crop_x), int(p2_roi[1]+crop_y))
                cv2.line(warp_color, p1, p2, (0,0,255), 2)
                mid = ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2)
                cv2.putText(warp_color, f"x={filtered_edge_mm:.1f}mm", mid, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            cv2.putText(warp_color, f"Min Edge x: {filtered_edge_mm:.1f} mm", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)
            cv2.putText(warp_color, f"Distance d: {d_mm:.1f} mm", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)

        cv2.imshow("Warp & Square Edges", warp_color)
        cv2.polylines(disp, [outer.astype(int)], True, (0,255,0), 3)

    cv2.imshow("A4 Detection", disp)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()







