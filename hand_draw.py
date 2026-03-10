"""
مشروع الرسم بحركة اليد ✋🎨
Hand Tracking Drawing Application

استخدم إصبع السبابة للرسم في الهواء!
- السبابة فقط مرفوعة = رسم
- السبابة + الوسطى مرفوعتان = تحريك بدون رسم (وضع التحديد)
- حرك يدك فوق الألوان في الأعلى لتغيير اللون
- اضغط + / - لتغيير سمك القلم
- اضغط S لحفظ الرسم
- اضغط C لمسح اللوحة
- اضغط Q للخروج
"""

import cv2
import numpy as np
import os
import urllib.request
from datetime import datetime

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)


# ====== مسار ملف النموذج ======
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")


def download_model():
    """تحميل ملف نموذج اليد إذا لم يكن موجوداً"""
    if not os.path.exists(MODEL_PATH):
        print("📥 جاري تحميل نموذج تتبع اليد... (مرة واحدة فقط)")
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("✅ تم تحميل النموذج بنجاح!")
        except Exception as e:
            print(f"❌ خطأ في تحميل النموذج: {e}")
            print(f"   يرجى تحميله يدوياً من:\n   {MODEL_URL}")
            print(f"   وحفظه في:\n   {MODEL_PATH}")
            return False
    return True


class HandDetector:
    """كاشف اليد باستخدام MediaPipe Tasks API"""

    def __init__(self, max_hands=1, detection_confidence=0.7, tracking_confidence=0.7):
        # إنشاء HandLandmarker
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=tracking_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.landmarker = HandLandmarker.create_from_options(options)

        # أرقام أطراف الأصابع
        self.tip_ids = [4, 8, 12, 16, 20]  # إبهام، سبابة، وسطى، بنصر، خنصر

        # آخر نتائج
        self.last_result = None

        # ====== تنعيم مواقع النقاط (Smoothing) ======
        self.smoothing_factor = 0.6  # كلما زاد = أنعم لكن أبطأ استجابة (0.0 - 1.0)
        self.smoothed_landmarks = None  # آخر مواقع منعّمة

    def find_hands(self, frame, draw=True):
        """البحث عن اليد في الإطار"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        self.last_result = self.landmarker.detect(mp_image)

        if draw and self.last_result.hand_landmarks:
            for hand_landmarks in self.last_result.hand_landmarks:
                self._draw_landmarks(frame, hand_landmarks)

        return frame

    def _draw_landmarks(self, frame, hand_landmarks):
        """رسم نقاط ووصلات اليد على الإطار (من بيانات MediaPipe الخام)"""
        h, w, _ = frame.shape
        points = []
        for lm in hand_landmarks:
            px, py = int(lm.x * w), int(lm.y * h)
            points.append((px, py))
        self._draw_hand_points(frame, points)

    def _draw_smoothed_landmarks(self, frame, landmarks):
        """رسم نقاط ووصلات اليد من مواقع منعّمة (smoothed)"""
        points = [(lm[1], lm[2]) for lm in landmarks]
        self._draw_hand_points(frame, points)

    def _draw_hand_points(self, frame, points):
        """رسم نقاط ووصلات اليد من قائمة إحداثيات (px, py)"""
        # رسم الوصلات
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17),
        ]
        for start, end in connections:
            if start < len(points) and end < len(points):
                cv2.line(frame, points[start], points[end], (0, 255, 100), 2)

        # رسم النقاط
        for i, pt in enumerate(points):
            color = (0, 0, 255) if i in self.tip_ids else (255, 200, 0)
            cv2.circle(frame, pt, 5, color, -1)

    def get_landmark_positions(self, frame, hand_index=0):
        """الحصول على مواقع نقاط اليد مع تنعيم الحركة"""
        landmarks = []
        if self.last_result and self.last_result.hand_landmarks:
            if hand_index < len(self.last_result.hand_landmarks):
                hand = self.last_result.hand_landmarks[hand_index]
                h, w, _ = frame.shape

                raw_positions = []
                for i, lm in enumerate(hand):
                    px, py = lm.x * w, lm.y * h
                    raw_positions.append((px, py))

                # تطبيق التنعيم (Exponential Moving Average)
                if self.smoothed_landmarks is None or len(self.smoothed_landmarks) != len(raw_positions):
                    self.smoothed_landmarks = raw_positions[:]
                else:
                    sf = self.smoothing_factor
                    self.smoothed_landmarks = [
                        (sf * prev[0] + (1 - sf) * curr[0],
                         sf * prev[1] + (1 - sf) * curr[1])
                        for prev, curr in zip(self.smoothed_landmarks, raw_positions)
                    ]

                for i, (sx, sy) in enumerate(self.smoothed_landmarks):
                    landmarks.append((i, int(sx), int(sy)))
        else:
            # لا يد مكتشفة - إعادة تعيين التنعيم
            self.smoothed_landmarks = None
        return landmarks

    def fingers_up(self, landmarks):
        """تحديد الأصابع المرفوعة - ترجع قائمة من 0 و 1"""
        if not landmarks or len(landmarks) < 21:
            return []

        fingers = []

        # الإبهام - مقارنة أفقية (x)
        if landmarks[self.tip_ids[0]][1] < landmarks[self.tip_ids[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)

        # باقي الأصابع - مقارنة عمودية (y) - الأعلى = أصغر
        for i in range(1, 5):
            if landmarks[self.tip_ids[i]][2] < landmarks[self.tip_ids[i] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

    def close(self):
        """إغلاق الكاشف"""
        self.landmarker.close()


class DrawingApp:
    """تطبيق الرسم الرئيسي"""

    def __init__(self):
        # إعدادات الكاميرا
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # أبعاد الإطار
        self.frame_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # كاشف اليد
        self.detector = HandDetector()

        # لوحة الرسم (شفافة - سوداء)
        self.canvas = np.zeros((self.frame_h, self.frame_w, 3), np.uint8)

        # ========== إعدادات الرسم ==========
        self.brush_thickness = 8
        self.eraser_thickness = 60
        self.min_thickness = 3
        self.max_thickness = 30

        # الألوان المتاحة (BGR)
        self.colors = {
            "Red": (0, 0, 255),
            "Green": (0, 255, 0),
            "Blue": (255, 50, 50),
            "Yellow": (0, 255, 255),
            "Purple": (255, 0, 150),
            "Orange": (0, 165, 255),
            "Eraser": (0, 0, 0),
        }
        self.color_list = list(self.colors.values())
        self.color_names = list(self.colors.keys())
        self.current_color = self.color_list[2]  # أزرق كإفتراضي
        self.current_color_name = self.color_names[2]

        # ارتفاع شريط الأدوات
        self.toolbar_h = 80
        self.btn_ranges = []

        # نقطة الرسم السابقة
        self.prev_x, self.prev_y = 0, 0

        # ========== إعدادات الثبات ==========
        self.min_move_threshold = 3    # أقل مسافة بكسل لتسجيل حركة (يمنع الاهتزاز)
        self.max_jump_distance = 150   # أقصى مسافة قفزة مسموحة (يمنع الخطوط العشوائية)

        # مجلد الحفظ
        self.save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_drawings")
        os.makedirs(self.save_dir, exist_ok=True)

        # حالة الرسالة المؤقتة
        self.message = ""
        self.message_timer = 0

        # مؤقت قبض اليد (لمنع التكرار)
        self.fist_cooldown = 0

        # أزرار الشريط السفلي التفاعلية
        self.bottom_btn_ranges = []
        self.bottom_btn_cooldown = 0

    def draw_toolbar(self, frame):
        """رسم شريط الأدوات في أعلى الشاشة"""
        # خلفية الشريط
        cv2.rectangle(frame, (0, 0), (self.frame_w, self.toolbar_h), (40, 40, 40), -1)
        cv2.line(frame, (0, self.toolbar_h), (self.frame_w, self.toolbar_h), (100, 100, 100), 2)

        num_colors = len(self.color_list)
        btn_w = min(140, self.frame_w // num_colors - 10)
        total_w = num_colors * (btn_w + 10) - 10
        start_x = (self.frame_w - total_w) // 2

        self.btn_ranges = []

        for i, (name, color) in enumerate(self.colors.items()):
            x1 = start_x + i * (btn_w + 10)
            x2 = x1 + btn_w
            y1 = 10
            y2 = self.toolbar_h - 10
            self.btn_ranges.append((x1, y1, x2, y2, i))

            # تلوين الزر
            if name == "Eraser":
                cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), -1)
                cv2.putText(frame, "Eraser", (x1 + 10, y1 + 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)

            # إطار التحديد
            if i == self.color_list.index(self.current_color):
                cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (255, 255, 255), 3)

        return frame

    def draw_hud(self, frame, finger_pos=None):
        """رسم معلومات على الشاشة (HUD) مع أزرار تفاعلية"""
        bar_h = 75
        bar_y = self.frame_h - bar_h

        # خلفية شريط المعلومات السفلي
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, bar_y), (self.frame_w, self.frame_h), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.line(frame, (0, bar_y), (self.frame_w, bar_y), (80, 80, 80), 1)

        # معلومات القلم (أعلى يسار)
        info_text = f"Brush: {self.brush_thickness}px | Color: {self.current_color_name}"
        cv2.putText(frame, info_text, (15, bar_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 2)

        # تعليمات اليد (أعلى يمين)
        hand_hints = "Index=Draw | Index+Middle=Select | Fist=Erase"
        hint_w = cv2.getTextSize(hand_hints, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0]
        cv2.putText(frame, hand_hints, (self.frame_w - hint_w - 15, bar_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 200, 255), 1)

        # ===== أزرار تفاعلية (قابلة للضغط باليد) =====
        buttons = [
            ("Save", (50, 180, 50)),
            ("Clear", (50, 50, 200)),
            ("Brush +", (180, 130, 40)),
            ("Brush -", (40, 130, 180)),
        ]
        btn_w = 110
        btn_h = 32
        total_btns_w = len(buttons) * (btn_w + 12) - 12
        start_x = (self.frame_w - total_btns_w) // 2
        btn_y1 = bar_y + 32
        btn_y2 = btn_y1 + btn_h

        self.bottom_btn_ranges = []

        for i, (label, color) in enumerate(buttons):
            bx1 = start_x + i * (btn_w + 12)
            bx2 = bx1 + btn_w
            self.bottom_btn_ranges.append((bx1, btn_y1, bx2, btn_y2, label))

            # تحقق إذا الإصبع فوق الزر (تأثير التحديد)
            is_hovered = False
            if finger_pos:
                fx, fy = finger_pos
                if bx1 <= fx <= bx2 and btn_y1 <= fy <= btn_y2:
                    is_hovered = True

            if is_hovered:
                # زر محدد - أفتح
                bright_color = tuple(min(c + 60, 255) for c in color)
                cv2.rectangle(frame, (bx1, btn_y1), (bx2, btn_y2), bright_color, -1)
                cv2.rectangle(frame, (bx1, btn_y1), (bx2, btn_y2), (255, 255, 255), 2)
            else:
                cv2.rectangle(frame, (bx1, btn_y1), (bx2, btn_y2), color, -1)
                cv2.rectangle(frame, (bx1, btn_y1), (bx2, btn_y2), (100, 100, 100), 1)

            # نص الزر
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            tx = bx1 + (btn_w - text_size[0]) // 2
            ty = btn_y1 + (btn_h + text_size[1]) // 2
            cv2.putText(frame, label, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # رسالة مؤقتة
        if self.message_timer > 0:
            self.message_timer -= 1
            text_size = cv2.getTextSize(self.message, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
            cx = (self.frame_w - text_size[0]) // 2
            cy = self.frame_h // 2
            cv2.rectangle(frame, (cx - 20, cy - 40), (cx + text_size[0] + 20, cy + 15), (0, 0, 0), -1)
            cv2.rectangle(frame, (cx - 20, cy - 40), (cx + text_size[0] + 20, cy + 15), (255, 255, 255), 2)
            cv2.putText(frame, self.message, (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        return frame

    def show_message(self, text, duration=40):
        """عرض رسالة مؤقتة على الشاشة"""
        self.message = text
        self.message_timer = duration

    def check_toolbar_selection(self, x, y):
        """التحقق من اختيار لون من شريط الأدوات"""
        for (x1, y1, x2, y2, idx) in self.btn_ranges:
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.current_color = self.color_list[idx]
                self.current_color_name = self.color_names[idx]
                if self.current_color_name == "Eraser":
                    self.show_message("Eraser Mode", 30)
                else:
                    self.show_message(f"Color: {self.current_color_name}", 30)
                return True
        return False

    def check_bottom_buttons(self, x, y):
        """التحقق من الضغط على أزرار الشريط السفلي"""
        if self.bottom_btn_cooldown > 0:
            return False
        for (bx1, by1, bx2, by2, label) in self.bottom_btn_ranges:
            if bx1 <= x <= bx2 and by1 <= y <= by2:
                if label == "Save":
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"drawing_{timestamp}.png"
                    filepath = os.path.join(self.save_dir, filename)
                    cv2.imwrite(filepath, self.canvas)
                    self.show_message(f"Saved: {filename}", 50)
                    print(f"\U0001f4be تم حفظ الرسم: {filepath}")
                elif label == "Clear":
                    self.canvas = np.zeros((self.frame_h, self.frame_w, 3), np.uint8)
                    self.show_message("Canvas Cleared!", 40)
                    print("\U0001f5d1\ufe0f تم مسح اللوحة")
                elif label == "Brush +":
                    self.brush_thickness = min(self.brush_thickness + 2, self.max_thickness)
                    self.show_message(f"Brush Size: {self.brush_thickness}px", 25)
                elif label == "Brush -":
                    self.brush_thickness = max(self.brush_thickness - 2, self.min_thickness)
                    self.show_message(f"Brush Size: {self.brush_thickness}px", 25)
                self.bottom_btn_cooldown = 25  # منع التكرار السريع
                return True
        return False

    def run(self):
        """تشغيل التطبيق"""
        print("=" * 50)
        print("  مشروع الرسم بحركة اليد ✋🎨")
        print("  Hand Tracking Drawing App")
        print("=" * 50)
        print("\nالتعليمات:")
        print("  - ارفع إصبع السبابة فقط للرسم")
        print("  - ارفع السبابة + الوسطى للتحريك")
        print("  - حرك يدك فوق الألوان لتغييرها")
        print("  - S = حفظ | C = مسح | Q = خروج")
        print("  - +/- = تكبير/تصغير القلم")
        print("-" * 50)

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ خطأ في قراءة الكاميرا!")
                    break

                # عكس الإطار (مرآة)
                frame = cv2.flip(frame, 1)

                # إنشاء خلفية سوداء كحلية بدلاً من صورة الكاميرا
                display = np.zeros((self.frame_h, self.frame_w, 3), np.uint8)
                display[:] = (40, 20, 10)  # لون أسود كحلي (BGR)

                # البحث عن اليد (الكشف على إطار الكاميرا)
                self.detector.find_hands(frame, draw=False)
                # الحصول على المواقع المنعّمة
                landmarks = self.detector.get_landmark_positions(frame)
                # رسم نقاط اليد المنعّمة على الخلفية الداكنة
                if landmarks:
                    self.detector._draw_smoothed_landmarks(display, landmarks)

                if landmarks:
                    # موقع السبابة
                    x1, y1 = landmarks[8][1], landmarks[8][2]
                    # موقع الوسطى
                    x2, y2 = landmarks[12][1], landmarks[12][2]

                    # تحديد الأصابع المرفوعة
                    fingers = self.detector.fingers_up(landmarks)

                    if len(fingers) >= 3:
                        # تقليل مؤقت القبض
                        if self.fist_cooldown > 0:
                            self.fist_cooldown -= 1

                        # ===== قبض اليد: مسح الرسمة المتصلة ✊ =====
                        if sum(fingers) == 0 and self.fist_cooldown == 0:
                            # موقع وسط الكف (landmark 9)
                            palm_x, palm_y = landmarks[9][1], landmarks[9][2]

                            # تحقق إذا الكف فوق رسمة
                            gray_c = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
                            _, binary = cv2.threshold(gray_c, 5, 255, cv2.THRESH_BINARY)

                            # البحث في منطقة حول الكف
                            search_r = 30
                            py_start = max(0, palm_y - search_r)
                            py_end = min(self.frame_h, palm_y + search_r)
                            px_start = max(0, palm_x - search_r)
                            px_end = min(self.frame_w, palm_x + search_r)

                            region = binary[py_start:py_end, px_start:px_end]
                            if region.any():
                                # تحديد المكونات المتصلة
                                num_labels, labels = cv2.connectedComponents(binary)

                                # إيجاد label الرسمة اللي لمسناها
                                touched_labels = set()
                                for dy in range(-search_r, search_r + 1, 3):
                                    for dx in range(-search_r, search_r + 1, 3):
                                        cy = palm_y + dy
                                        cx = palm_x + dx
                                        if 0 <= cy < self.frame_h and 0 <= cx < self.frame_w:
                                            lbl = labels[cy, cx]
                                            if lbl > 0:
                                                touched_labels.add(lbl)

                                # حذف كل الرسمات المتصلة الملموسة
                                if touched_labels:
                                    for lbl in touched_labels:
                                        mask = (labels == lbl)
                                        self.canvas[mask] = (0, 0, 0)
                                    self.show_message("Stroke Erased!", 30)
                                    self.fist_cooldown = 20
                                    print("✊ تم مسح رسمة متصلة")

                            self.prev_x, self.prev_y = 0, 0

                            # رسم دائرة عند الكف للتوضيح
                            cv2.circle(display, (palm_x, palm_y), search_r, (0, 0, 255), 2)

                        # ===== وضع التحديد: السبابة + الوسطى مرفوعتان =====
                        elif fingers[1] == 1 and fingers[2] == 1:
                            self.prev_x, self.prev_y = 0, 0

                            # التحقق من اختيار لون من الشريط العلوي
                            if y1 < self.toolbar_h:
                                self.check_toolbar_selection(x1, y1)

                            # التحقق من الضغط على أزرار الشريط السفلي
                            bar_y = self.frame_h - 75
                            if y1 > bar_y:
                                self.check_bottom_buttons(x1, y1)

                            # مؤشر التحديد
                            cv2.rectangle(display, (x1 - 15, y1 - 15), (x1 + 15, y1 + 15),
                                          self.current_color if self.current_color_name != "Eraser" else (200, 200, 200), 2)

                        # ===== وضع الرسم: السبابة فقط مرفوعة =====
                        elif fingers[1] == 1 and fingers[2] == 0:
                            thickness = self.eraser_thickness if self.current_color_name == "Eraser" else self.brush_thickness
                            draw_color = self.current_color if self.current_color_name != "Eraser" else (200, 200, 200)
                            cv2.circle(display, (x1, y1), thickness // 2, draw_color, 2)

                            if self.prev_x == 0 and self.prev_y == 0:
                                self.prev_x, self.prev_y = x1, y1

                            # حساب المسافة من النقطة السابقة
                            dist = ((x1 - self.prev_x) ** 2 + (y1 - self.prev_y) ** 2) ** 0.5

                            # تجاهل الحركة الصغيرة جداً (اهتزاز)
                            if dist < self.min_move_threshold:
                                pass  # لا ترسم - الحركة أصغر من حد الاهتزاز
                            # تجاهل القفزات الكبيرة (يد خرجت ورجعت)
                            elif dist > self.max_jump_distance:
                                self.prev_x, self.prev_y = x1, y1  # تحديث بدون رسم
                            else:
                                # الرسم على Canvas
                                if self.current_color_name == "Eraser":
                                    cv2.circle(self.canvas, (x1, y1), self.eraser_thickness // 2, (0, 0, 0), -1)
                                    cv2.line(self.canvas, (self.prev_x, self.prev_y), (x1, y1),
                                             (0, 0, 0), self.eraser_thickness)
                                else:
                                    cv2.line(self.canvas, (self.prev_x, self.prev_y), (x1, y1),
                                             self.current_color, self.brush_thickness)
                                self.prev_x, self.prev_y = x1, y1
                        else:
                            self.prev_x, self.prev_y = 0, 0

                # ======= دمج الCanvas مع الخلفية الداكنة =======
                gray_canvas = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
                _, mask = cv2.threshold(gray_canvas, 5, 255, cv2.THRESH_BINARY)
                mask_inv = cv2.bitwise_not(mask)

                display_bg = cv2.bitwise_and(display, display, mask=mask_inv)
                canvas_fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
                display = cv2.add(display_bg, canvas_fg)

                # تقليل مؤقت الأزرار السفلية
                if self.bottom_btn_cooldown > 0:
                    self.bottom_btn_cooldown -= 1

                # موقع الإصبع لتأثير التحديد على الأزرار
                finger_pos = None
                if landmarks:
                    fingers = self.detector.fingers_up(landmarks)
                    if len(fingers) >= 3 and fingers[1] == 1 and fingers[2] == 1:
                        finger_pos = (landmarks[8][1], landmarks[8][2])

                # رسم شريط الأدوات والمعلومات
                display = self.draw_toolbar(display)
                display = self.draw_hud(display, finger_pos=finger_pos)

                # عرض الإطار
                cv2.imshow("Hand Drawing - Press Q to Quit", display)

                # ======= معالجة المفاتيح =======
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q') or key == ord('Q'):
                    print("\n👋 مع السلامة!")
                    break
                elif key == ord('c') or key == ord('C'):
                    self.canvas = np.zeros((self.frame_h, self.frame_w, 3), np.uint8)
                    self.show_message("Canvas Cleared!", 40)
                    print("🗑️ تم مسح اللوحة")
                elif key == ord('s') or key == ord('S'):
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"drawing_{timestamp}.png"
                    filepath = os.path.join(self.save_dir, filename)
                    cv2.imwrite(filepath, self.canvas)
                    self.show_message(f"Saved: {filename}", 50)
                    print(f"💾 تم حفظ الرسم: {filepath}")
                elif key == ord('+') or key == ord('='):
                    self.brush_thickness = min(self.brush_thickness + 2, self.max_thickness)
                    self.show_message(f"Brush Size: {self.brush_thickness}px", 25)
                elif key == ord('-') or key == ord('_'):
                    self.brush_thickness = max(self.brush_thickness - 2, self.min_thickness)
                    self.show_message(f"Brush Size: {self.brush_thickness}px", 25)

        finally:
            # تنظيف
            self.detector.close()
            self.cap.release()
            cv2.destroyAllWindows()


# ======= نقطة البداية =======
if __name__ == "__main__":
    if not download_model():
        print("⚠️ لا يمكن تشغيل البرنامج بدون ملف النموذج.")
    else:
        app = DrawingApp()
        app.run()
